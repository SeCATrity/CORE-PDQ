from pathlib import Path
import numpy as np

# 1. 실험의 핵심 X축: L2 budget (0 to 5, interval 0.5)
# [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
EPSILONS = [float(x) for x in np.arange(1,6,1)]

# 2. 공격 설정
QUERY_BUDGET = 500
SEED = 1234

# 3. 이미지 범위 설정 (L2 계산 및 공격 시 [0, 1] 정규화 기준)
PIXEL_RANGE = (0.0, 1.0)

# 4. 경로 설정 (기본 구조 유지)
PROJECT_ROOT = Path(__file__).resolve().parents[1] # 프로젝트 루트 기준
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 5. 데이터셋 위치
# DATASETS_SUBSET_DIR = PROJECT_ROOT / "datasets_subset"
DATASETS_SUBSET_DIR = Path("/home/nus/nan/diffusion/dataset_COCO")

# 6. 로그 파일명 (기본값)
CSV_PATH = RESULTS_DIR / "evasion_logs.csv"
SUMMARY_PATH = RESULTS_DIR / "summary.json"