import pandas as pd
import numpy as np
import argparse
import os

def rotate_vectors(df, degree):
    # 度数法をラジアンに変換
    theta = np.radians(degree)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    
    # 0列目から5列目までを強制的に数値型に変換（エラーになる文字列はNaNにする）
    for i in range(6):
        df.iloc[:, i] = pd.to_numeric(df.iloc[:, i], errors='coerce')

    # NaN（数値でない行）を一旦除外して計算
    # 1-3列目 (x1, y1, z1)
    x1 = df.iloc[:, 0].values
    z1 = df.iloc[:, 2].values
    df.iloc[:, 0] = x1 * cos_t + z1 * sin_t
    df.iloc[:, 2] = -x1 * sin_t + z1 * cos_t
    
    # 4-6列目 (x2, y2, z2)
    x2 = df.iloc[:, 3].values
    z2 = df.iloc[:, 5].values
    df.iloc[:, 3] = x2 * cos_t + z2 * sin_t
    df.iloc[:, 5] = -x2 * sin_t + z2 * cos_t
    
    return df

def main():
    parser = argparse.ArgumentParser(description='カメラ設置誤差補正スクリプト 2025版')
    parser.add_argument('--path', type=str, help='CSVファイルのパス')
    parser.add_argument('--angle', type=float, help='補正角度（度数法）')
    
    args = parser.parse_args()

    if not os.path.exists(args.path):
        print(f"Error: ファイルが見つかりません: {args.path}")
        return

    # CSVの読み込み（ヘッダーがあることを前提とし、ない場合はheader=Noneに書き換えてください）
    try:
        # 最初の数行を見てヘッダーがあるか自動推論
        df = pd.read_csv(args.path)
    except Exception as e:
        print(f"Error: CSVの読み込みに失敗しました: {e}")
        return

    # 補正実行
    try:
        corrected_df = rotate_vectors(df, args.angle)
        # 上書き保存（floatの精度を指定し、余計なindexは含めない）
        corrected_df.to_csv(args.path, index=False, float_format='%.6f')
        print(f"Successfully corrected: {args.path} with {args.angle} degrees.")
    except Exception as e:
        print(f"Error during calculation: {e}")

if __name__ == "__main__":
    main()
