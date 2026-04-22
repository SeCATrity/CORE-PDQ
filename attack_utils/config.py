from pathlib import Path
import numpy as np

# 1. 실험의 핵심 X축: L2 budget (1 to 5, interval 1)
EPSILONS = [float(x) for x in np.arange(1,6,1)]

# 2. 공격 설정
QUERY_BUDGET = 500
SEED = 1234

# 3. 이미지 범위 설정 (L2 계산 및 공격 시 [0, 1] 정규화 기준)
PIXEL_RANGE = (0.0, 1.0)

# # 6. 로그 파일명 (기본값)
# CSV_PATH = RESULTS_DIR / "evasion_logs.csv"
# SUMMARY_PATH = RESULTS_DIR / "summary.json"