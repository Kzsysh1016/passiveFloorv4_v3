#!/usr/bin/env python3
"""
シンプル版データ生成スクリプト
- 複数CSVファイル（4人分）を1つの.npzに統合
- 正規化済みデータをそのまま保存
- 時間窓の処理はLSTM/訓練側で実施
"""

import argparse
import glob
import os
import csv
import numpy as np
from typing import List, Dict, Tuple


def read_simple_csv(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    CSVファイルから時系列データを読み込み（正規化済み前提）
    
    Returns: (heads, bodies, audio)
        heads: (T, 3) 顔向きベクトル
        bodies: (T, 3) 身体方向ベクトル
        audio: (T,) 発話特徴量
    """
    heads = []
    bodies = []
    audio = []

    with open(path, newline='', encoding='utf-8-sig') as fh:
        reader = csv.reader(fh)
        first = next(reader, None)
        
        if first is None:
            return (np.zeros((0, 3), dtype=np.float32),
                    np.zeros((0, 3), dtype=np.float32),
                    np.array([], dtype=np.float32))

        def is_number(s):
            try:
                float(s)
                return True
            except:
                return False

        # ヘッダー判定
        if len(first) >= 2 and not is_number(first[0]) and not is_number(first[1]):
            pass  # ヘッダー行として消費
        else:
            # 最初の行がデータ
            def process_row(row):
                if len(row) < 7:
                    return
                
                # CSV形式: head_x, head_y, head_z, body_x, body_y, body_z, audio
                # または: index, head_x, head_y, head_z, body_x, body_y, body_z, audio
                if len(row) == 7:
                    idx_hx = 0
                else:
                    idx_hx = 1
                
                try:
                    hx = float(row[idx_hx])
                    hy = float(row[idx_hx + 1])
                    hz = float(row[idx_hx + 2])
                    bx = float(row[idx_hx + 3])
                    by = float(row[idx_hx + 4])
                    bz = float(row[idx_hx + 5])
                    a = float(row[idx_hx + 6])
                except (ValueError, IndexError):
                    return

                heads.append([hx, hy, hz])
                bodies.append([bx, by, bz])
                audio.append(a)

            process_row(first)

        # 残りの行を処理
        for row in reader:
            if not row or len(row) < 7:
                continue
            
            if len(row) == 7:
                idx_hx = 0
            else:
                idx_hx = 1
            
            try:
                hx = float(row[idx_hx])
                hy = float(row[idx_hx + 1])
                hz = float(row[idx_hx + 2])
                bx = float(row[idx_hx + 3])
                by = float(row[idx_hx + 4])
                bz = float(row[idx_hx + 5])
                a = float(row[idx_hx + 6])
            except (ValueError, IndexError):
                continue

            heads.append([hx, hy, hz])
            bodies.append([bx, by, bz])
            audio.append(a)

    if len(heads) == 0:
        return (np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.array([], dtype=np.float32))

    return (np.array(heads, dtype=np.float32),
            np.array(bodies, dtype=np.float32),
            np.array(audio, dtype=np.float32))


def merge_files(paths: List[str]) -> Dict:
    """
    複数CSVファイルを統合し、参加者×時刻×特徴量の形式に変換
    """
    parts = []
    max_frames = 0
    
    for p in paths:
        heads, bodies, audio = read_simple_csv(p)
        T = heads.shape[0]
        
        parts.append({
            'path': p,
            'heads': heads,
            'bodies': bodies,
            'audio': audio,
            'num_frames': T
        })
        
        max_frames = max(max_frames, T)

    if max_frames == 0:
        print("Error: no valid data found in any input files.")
        return {
            'heads': np.zeros((0, 0, 3), dtype=np.float32),
            'bodies': np.zeros((0, 0, 3), dtype=np.float32),
            'audio': np.zeros((0, 0), dtype=np.float32),
            'frame_numbers': np.array([], dtype=int),
            'participants': np.array([], dtype=object)
        }

    # フレーム番号を生成
    frame_numbers = np.arange(max_frames, dtype=int)

    P = len(parts)
    T = max_frames

    heads_arr = np.zeros((P, T, 3), dtype=np.float32)
    bodies_arr = np.zeros((P, T, 3), dtype=np.float32)
    audio_arr = np.zeros((P, T), dtype=np.float32)

    for i, p in enumerate(parts):
        if p['num_frames'] == 0:
            print(f"Warning: {p['path']} had no valid rows -> zero-filled.")
            continue

        T_p = p['num_frames']
        heads_arr[i, :T_p, :] = p['heads']
        bodies_arr[i, :T_p, :] = p['bodies']
        audio_arr[i, :T_p] = p['audio']

        if T_p < T:
            print(f"Info: {p['path']} has {T_p} frames (padded to {T} with zeros)")

    return {
        'heads': heads_arr,              # (P, T, 3)
        'bodies': bodies_arr,            # (P, T, 3)
        'audio': audio_arr,              # (P, T)
        'frame_numbers': frame_numbers,  # (T,)
        'participants': np.array([os.path.basename(p['path']) for p in parts], dtype=object)
    }


def main():
    ap = argparse.ArgumentParser(
        description="Merge multiple CSV files into a single .npz for conversation floor detection"
    )
    ap.add_argument("--input_dir", type=str, default=None, 
                    help="Directory containing CSV files")
    ap.add_argument("--pattern", type=str, default="*.csv", 
                    help="CSV file pattern (default: *.csv)")
    ap.add_argument("--files", nargs="*", default=None, 
                    help="Explicit list of CSV files")
    ap.add_argument("--out", required=True, 
                    help="Output .npz file path")
    
    args = ap.parse_args()

    # CSVファイル取得
    if args.files:
        files = args.files
    elif args.input_dir:
        files = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))
    else:
        raise SystemExit("Error: Provide --input_dir or --files")

    if not files:
        raise SystemExit("Error: No CSV files found")

    print(f"Found {len(files)} CSV files:")
    for f in files:
        print(f"  - {f}")

    # CSVを統合
    print("\nMerging CSV files...")
    merged = merge_files(files)
    
    P, T, _ = merged['heads'].shape
    print(f"Merged data shape:")
    print(f"  Participants: {P}")
    print(f"  Frames: {T}")
    print(f"  heads: {merged['heads'].shape}")
    print(f"  bodies: {merged['bodies'].shape}")
    print(f"  audio: {merged['audio'].shape}")

    # 保存
    print(f"\nSaving to: {args.out}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    np.savez_compressed(
        args.out,
        participants=merged['participants'],
        frame_numbers=merged['frame_numbers'],
        heads=merged['heads'],
        bodies=merged['bodies'],
        audio=merged['audio']
    )

    print(f"\nSuccess! Data saved to: {args.out}")
    print(f"Participants: {list(merged['participants'])}")
    print(f"Total frames: {T}")


if __name__ == "__main__":
    main()
