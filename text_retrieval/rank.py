"""Search every question against the whole corpus, and score the results.

The model turns each question and each document (about 3.4M paragraphs or 509K figures)
into a vector, and the score is how close the two are (cosine similarity). Corpus vectors
are computed once per model and saved in chunks (the "vector cache"), so a stopped run
continues where it was and the live search (search.py) never computes them again.
"""

import json
import math
import re
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from shared.devices import GB, map_on_devices, pick_devices

from . import data  # noqa: F401  (sets HF_HOME before sentence_transformers loads)


def cache_folder(cache_dir, model_name, corpus_name, precision):
    """
    Return the vector-cache folder of one model and corpus.

    For example emb_sentence-transformers_all-mpnet-base-v2__paragraph_len384__fp16.
    router/settings.json points at one of these names, so keep the rule.
    """
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{model_name}__{corpus_name}__{precision}")
    return Path(cache_dir) / f"emb_{safe}"


def model_label(model_dir):
    """Return a trained model's cache label: its path and save time, so a retrained model never reuses old vectors."""
    stamp = int(
        max(f.stat().st_mtime for f in Path(model_dir).rglob("*") if f.is_file())
    )
    return f"{model_dir}@{stamp}"


def load_encoder(model_path, max_seq_length, precision, device):
    """Load a Sentence-BERT model in fp16 or fp32."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_path, device=device)
    model.max_seq_length = max_seq_length
    if precision == "fp16":
        model.half()
    return model


def _encode_chunk(batch_size, model, chunk):
    """Encode the texts of one chunk and save them to its file."""
    file, texts = chunk
    emb = model.encode_document(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    tmp = file.with_suffix(".tmp.npy")
    np.save(tmp, emb.astype(np.float16))
    tmp.rename(file)  # only a complete chunk gets its final name
    return file


def encode_corpus_chunked(load, texts, ids, folder, chunk_size, batch_size, devices):
    """
    Encode the corpus chunk by chunk, saving each chunk as soon as it is done.

    Chunks are float16 and normalized, and each is encoded by one of the devices. Chunks
    already on disk are skipped, so a stopped run continues. load(device) returns the model.

    Cache folder: meta.json ({"n", "chunk_size"}), ids.npy, chunk_00000.npy, ...

    Returns
    -------
    list of Path
        The chunk files in corpus order.
    """
    folder.mkdir(parents=True, exist_ok=True)
    meta_file, ids_file = folder / "meta.json", folder / "ids.npy"
    meta = {"n": len(ids), "chunk_size": chunk_size}
    if meta_file.exists() and ids_file.exists():
        if (
            json.loads(meta_file.read_text()) != meta
            or np.load(ids_file).tolist() != ids
        ):
            print(
                f"[WARN] The cache in {folder} was made with a different corpus or chunk size; "
                "deleting its vectors and encoding again."
            )
            for f in folder.glob("chunk_*.npy"):
                f.unlink()
            meta_file.unlink()
    if not meta_file.exists():
        np.save(ids_file, np.array(ids))
        meta_file.write_text(json.dumps(meta))

    n_chunks = (len(texts) + chunk_size - 1) // chunk_size
    files = [folder / f"chunk_{c:05d}.npy" for c in range(n_chunks)]
    todo = [
        (f, texts[c * chunk_size : (c + 1) * chunk_size])
        for c, f in enumerate(files)
        if not f.exists()
    ]
    if todo:
        print(f"Encoding {len(todo)} of {n_chunks} chunks on {', '.join(devices)}")
        _, saved = map_on_devices(
            load, partial(_encode_chunk, batch_size), todo, devices
        )
        for f in saved:
            print(f"Saved {f.name}")
    return files


def chunked_search(q_emb, chunk_files, top_k, device, query_block=512):
    """Exact top_k for every question, one corpus chunk at a time. Returns (scores, corpus indices) on CPU."""
    q_all = torch.as_tensor(q_emb, dtype=torch.float32, device=device)
    n_q = q_all.shape[0]
    best_s = torch.full((n_q, 0), float("-inf"), device=device)
    best_i = torch.zeros((n_q, 0), dtype=torch.long, device=device)
    offset = 0
    for f in tqdm(chunk_files, desc="Searching"):
        chunk = torch.from_numpy(np.load(f)).to(device=device, dtype=torch.float32)
        new_s, new_i = [], []
        for b in range(0, n_q, query_block):
            s, i = (q_all[b : b + query_block] @ chunk.T).topk(
                min(top_k, chunk.shape[0]), dim=1
            )
            new_s.append(s)
            new_i.append(i + offset)
        all_s = torch.cat([best_s, torch.cat(new_s)], dim=1)
        all_i = torch.cat([best_i, torch.cat(new_i)], dim=1)
        best_s, keep = all_s.topk(min(top_k, all_s.shape[1]), dim=1)
        best_i = all_i.gather(1, keep)
        offset += chunk.shape[0]
        del chunk
    return best_s.cpu(), best_i.cpu()


@torch.no_grad()
def full_rank(model_path, label, ids, texts, queries, args, device):
    """
    Rank the whole corpus for every question.

    Encodes the corpus (or reuses the cache named by label), encodes the questions
    and keeps the top args.top_k.

    Returns
    -------
    dict
        {qid: [(doc_id, score), ...]} best first.
    """
    precision = "fp16" if device == "cuda" else "fp32"
    # An estimate with room to spare: 4 GB for the usual batch of 128.
    needed = (2 + args.encode_batch_size / 64) * GB
    devices = pick_devices(None, needed) if device == "cuda" else [device]
    device = devices[0]
    load = partial(load_encoder, model_path, args.max_seq_length, precision)
    model = load(device)

    folder = cache_folder(
        args.cache_dir, label, f"{args.task}_len{args.max_seq_length}", precision
    )
    print(f"Encoding the full corpus ({len(ids):,} items) -> {folder}")
    chunk_files = encode_corpus_chunked(
        load if len(devices) > 1 else {device: model}.get,
        texts,
        ids,
        folder,
        args.chunk_size,
        args.encode_batch_size,
        devices,
    )

    qids = list(queries)
    q_emb = model.encode_query(
        [queries[q] for q in qids],
        batch_size=args.encode_batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    scores, idx = chunked_search(q_emb, chunk_files, args.top_k, device)
    del model
    free_gpu()
    return {
        qid: [(ids[i], float(s)) for s, i in zip(scores[r].tolist(), idx[r].tolist())]
        for r, qid in enumerate(qids)
    }


def free_gpu():
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def dcg(gains):
    """Linear gains: a grade-2 document counts twice as much as a grade-1 one."""
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def evaluate_run(run, qrels, k=10, p_k=5, rel_threshold=1):
    """
    Mean scores of a run, and each question's nDCG@k.

      ndcg@k      graded; the ideal is the best order of all labeled documents of the question
      mrr         1 / rank of the first relevant document
      recall@k    share of relevant documents in the top k (also recall@100)
      p@p_k       share of the top p_k that is relevant
    Questions with no relevant document are left out.

    Parameters
    ----------
    run : dict
        {qid: [(doc_id, score), ...]} best first.
    qrels : dict
        {qid: {doc_id: grade}}.
    k, p_k : int, optional
        Cutoffs of the scores above.
    rel_threshold : int, optional
        A document is relevant at grade >= rel_threshold.

    Returns
    -------
    tuple of dict
        (means, {qid: ndcg@k}).
    """
    rows, per_query = defaultdict(list), {}
    for qid, labels in qrels.items():
        relevant = {d for d, g in labels.items() if g >= rel_threshold}
        if not relevant:
            continue
        ranked = [d for d, _ in run.get(qid, [])]
        ideal = dcg(sorted(labels.values(), reverse=True)[:k])
        ndcg = dcg([labels.get(d, 0) for d in ranked[:k]]) / ideal if ideal > 0 else 0.0
        rows[f"ndcg@{k}"].append(ndcg)
        per_query[qid] = ndcg
        rows["mrr"].append(
            next((1 / (i + 1) for i, d in enumerate(ranked) if d in relevant), 0.0)
        )
        rows[f"recall@{k}"].append(len(set(ranked[:k]) & relevant) / len(relevant))
        rows["recall@100"].append(len(set(ranked[:100]) & relevant) / len(relevant))
        rows[f"p@{p_k}"].append(len(set(ranked[:p_k]) & relevant) / p_k)
    return {m: sum(v) / len(v) for m, v in rows.items() if v}, per_query
