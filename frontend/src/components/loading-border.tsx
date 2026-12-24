export function LoadingBorder() {
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none absolute -inset-px rounded-[inherit] mask-[linear-gradient(to_right,transparent,black_10%,black_90%,transparent)]"
    >
      <div className="absolute inset-0 overflow-hidden rounded-[inherit] mask-[linear-gradient(#000_0_0),linear-gradient(#000_0_0)] mask-exclude [mask-clip:content-box,border-box] p-0.5 [clip-path:inset(50%_0_0_0)]">
        <div className="absolute inset-y-0 left-0 w-1/2 animate-[search-progress_1.6s_linear_infinite] bg-linear-to-r from-green-400/0 via-green-400/80 to-green-400/0 motion-reduce:w-full motion-reduce:animate-none motion-reduce:opacity-60" />
      </div>
    </div>
  );
}
