from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List

from config import CSV_PATH, RESULTS_DIR, SUMMARY_PATH

# Plot 생성에 필요한 핵심 필드들로 재정의
CSV_FIELDS = [
    "dataset",       # 4개의 데이터셋 구분용
    "model_type",    # basic_pdq, our_solution, cert_phash 등
    "epsilon",       # X축: L2 budget (0.0 ~ 5.0)
    "image_id",      # 개별 이미지 식별
    "best_distance", # Y축: Successfully flipped bits (T)
    "final_l2",      # 실제 이미지의 L2 (검증용)
    "queries",       # 참고용 쿼리 수
]

@dataclass
class MetricsLogger:
    csv_path: Path = CSV_PATH
    summary_path: Path = SUMMARY_PATH
    records: List[Dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        # 파일이 없을 때만 헤더를 작성 (이어쓰기 모드 지원)
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                writer.writeheader()

    def log(self, record: Dict) -> None:
        # CSV_FIELDS에 정의된 키값만 추출하여 저장
        row = {k: record.get(k) for k in CSV_FIELDS}
        self.records.append(row)
        with self.csv_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writerow(row)

    def _aggregate(self, rows: Iterable[Dict]) -> Dict:
        """
        데이터셋과 모델별로 그룹화하여 epsilon 대비 평균 flipped bits를 계산합니다.
        이는 나중에 Plot이 제대로 나올지 미리 확인하는 용도입니다.
        """
        summary = {}
        
        # 그룹화 키: (dataset, model_type, epsilon)
        groups: Dict[tuple, List[float]] = {}
        for r in rows:
            key = (r["dataset"], r["model_type"], float(r["epsilon"]))
            groups.setdefault(key, []).append(float(r["best_distance"]))

        for key, distances in groups.items():
            ds, model, eps = key
            if ds not in summary: summary[ds] = {}
            if model not in summary[ds]: summary[ds][model] = {}
            
            summary[ds][model][str(eps)] = {
                "avg_flipped_bits": sum(distances) / len(distances),
                "sample_count": len(distances)
            }
            
        return summary

    def save_summary(self) -> Dict:
        rows = self.records
        if not rows and self.csv_path.exists():
            with self.csv_path.open("r", newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)

        summary = self._aggregate(rows)
        with self.summary_path.open("w") as f:
            json.dump(summary, f, indent=2)
        return summary