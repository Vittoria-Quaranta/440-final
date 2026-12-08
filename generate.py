#!/bin/python3
import datetime
import subprocess

data_dir = "./data/"
out_dir = "./out/"

waves = [
    "wind_fortress_pixel.wav",
    "your_turn_alias_conrad_coldwood.wav",
]

def now():
    return datetime.datetime.now().strftime("%H:%M:%S")

for wave in waves:
    lossless = wave.replace(".wav", "") + "-lossless.vc3"
    print(f"{now()} \tencoding: \t{wave} \t-> {lossless}")
    subprocess.run(
        [
            "uv",
            "run",
            "encode",
            data_dir + wave,
            out_dir + lossless,
            "lossless",
        ],
        check=False,
    )
    lossless_wave = lossless.replace(".vc3", ".wav")
    print(f"{now()} \tdecoding: \t{lossless} \t-> {lossless_wave}")
    subprocess.run(
        ["uv", "run", "decode", out_dir + lossless, out_dir + lossless_wave],
        check=False,
    )
    for hop_length in [16, 32, 128, 512]:
        for quant_step in [128, 512, 1024, 2048, 4096]:
            lossy = wave.replace(".wav", "") + f"-{hop_length}-{quant_step}.vc3"
            print(f"{now()} \tencoding: \t{wave} \t-> {lossy}")
            subprocess.run(
                [
                    "uv",
                    "run",
                    "encode",
                    data_dir + wave,
                    out_dir + lossy,
                    "lossy",
                    str(hop_length),
                    str(quant_step),
                ],
                check=False,
            )
            lossy_wave = lossy.replace(".vc3", ".wav")
            print(f"{now()} \tdecoding: \t{lossy} \t-> {lossy_wave}")
            subprocess.run(
                ["uv", "run", "decode", out_dir + lossy, out_dir + lossy_wave],
                check=False,
            )
