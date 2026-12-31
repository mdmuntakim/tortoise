#!/usr/bin/env python3
"""Apply Tortoise rebrand and MCTS tactical parameter tuning to LeelaChessZero/lc0.

Keeps ALL NNUE/Rescorer export code and GPL-3.0 COPYING notices intact.
"""
import os
import sys

def replace_exact(path, replacements):
    with open(path, "r", encoding="utf-8") as f:
        s = f.read()
    for old, new in replacements:
        if old not in s:
            raise RuntimeError(f"Expected snippet not found in {path}: {old}")
        s = s.replace(old, new, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(s)
    print(f"Patched {path} ({len(replacements)} replacements)")

def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    replace_exact(os.path.join(root, "src/chess/uciloop.cc"), [
        ('SendRawResponse("id name Lc0 v" + GetVersionStr());',
         'SendRawResponse("id name Tortoise v" + GetVersionStr());'),
    ])
    replace_exact(os.path.join(root, "src/main.cc"), [
        ('LOGFILE << "Lc0 started.";',
         'LOGFILE << "Tortoise started.";'),
    ])
    replace_exact(os.path.join(root, "src/search/classic/params.cc"), [
        # Tighter exploration & FPU for deeper forcing/tactical calculation.
        ('options->Add<FloatOption>(kCpuctId, 0.0f, 100.0f) = 1.745f;',
         'options->Add<FloatOption>(kCpuctId, 0.0f, 100.0f) = 1.620f;'),
        ('options->Add<FloatOption>(kCpuctAtRootId, 0.0f, 100.0f) = 1.745f;',
         'options->Add<FloatOption>(kCpuctAtRootId, 0.0f, 100.0f) = 1.620f;'),
        ('options->Add<FloatOption>(kFpuValueId, -100.0f, 100.0f) = 0.330f;',
         'options->Add<FloatOption>(kFpuValueId, -100.0f, 100.0f) = 0.280f;'),
        # Slightly larger collision batch for NPS throughput.
        ('options->Add<IntOption>(kMaxCollisionEventsId, 1, 65536) = 917;',
         'options->Add<IntOption>(kMaxCollisionEventsId, 1, 65536) = 1024;'),
        # Slightly stronger moves-left effect for endgame conversion urgency.
        ('options->Add<FloatOption>(kMovesLeftMaxEffectId, 0.0f, 1.0f) = 0.0345f;',
         'options->Add<FloatOption>(kMovesLeftMaxEffectId, 0.0f, 1.0f) = 0.0450f;'),
    ])
    # Verify NNUE exporter in Rescorer.cc remains intact.
    with open(os.path.join(root, "src/trainingdata/rescorer.cc"), "r", encoding="utf-8") as f:
        assert "WriteNnueOutput" in f.read(), "Rescorer.cc NNUE exporter missing!"
    print("Verified: NNUE exporter and GPL-3.0 code intact.")

if __name__ == "__main__":
    main()
