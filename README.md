# CSCE 440 FINAL PROJECT CODE

## QUICK START

*NOTE: this project was developed using [uv](https://docs.astral.sh/uv/). Please
install it to run project code.*

`uv run encode INPUT.WAV OUTPUT.VC3 [lossless | lossy [HOP_LENGTH] [QUANT_STEP]]`
  
`uv run decode INPUT.VC3 OUTPUT.WAV`

## DESCRIPTION

Codec for the VC3 audio file format, created as a final project for CSCE 440:
Numerical Analysis. The VC3 format is really two different file formats:

1. A lossless format, which uses the five-point endpoint derivative forumla as a
   predictor for the next point in the waveform.
2. A lossy format, which uses the Modified Discrete Cosine Transform (MDCT) and
   quantization to simplify the waveform.

Each VC3 file starts with a header:

    +--VC3 File Header-----+---+---+---+---+-----+-------+-----+------+----+----+----+----+
    | 0 | 1 | 2 | 3 | 4    | 5 | 6 | 7 | 8 | 9   | 10    | 11  | 12   | 13 | 14 | 15 | 16 |
    +---+---+---+---+------+---+---+---+---+-----+-------+-----+------+----+----+----+----+
    | Magic Number  | Ver. | Samp. Rate    | Samp. Width | # Channels | # Frames          |
    +---------------+------+---------------+-------------+------------+-------------------+

The header is followed by a different body depending on the version:

- **Version 1 (Lossless):** 5 4-byte integers per audio channel (the seeds used
  to recover the waveforms), and then the encoded residuals.

- **Version 2 (Lossy):** 2 2-byte integers (the hop length and the quantization
  step used to transform and quantize the waveforms), and then the
  transformed/quantized waveforms. The hop length and quantization step can be
  changed via the command line --- they both default to 512. To increase
  compression, decrease the former and increase the later.

## RECREATING PRESENTATION AND REPORT FIGURES

### BENCHMARKS

*NOTE: `ffmpeg` must be installed and available in your shell's path*

**Codec Comparison Table:**

- Run `uv run src/benchmarks/comparisons.py` to generate `comparisons.csv` in
  `src/benchmarks/out/`

**VC3 (Lossy) Compression Ratio Heatmap:**

- Run `uv run src/benchmarks/hop-vs-quant.py` to generate `hop-vs-quant.png` in
  `src/benchmarks/out/`

### PRESENTATION ANIMATIONS

- Run `uv run presentation_animation/render_frames.py` to generate the animation
  frames in `presentation_animation/frames/`
