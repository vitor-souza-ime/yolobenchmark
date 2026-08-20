#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Benchmark comparativo YOLO (v5 -> v26), variante medium.

Objetivos da versão revisada:
- Fixar tamanho de entrada e batch para comparação justa.
- Executar warm-up antes das medições temporizadas.
- Aumentar o número de imagens e repetições.
- Corrigir a relação FPS x latência:
      FPS efetivo = N / tempo_total = 1000 / latência_média_ms
- Medir CPU, RAM e VRAM durante a fase temporizada.
- Registrar versões do ambiente computacional.
- Informar parâmetros e GFLOPs para o mesmo imgsz.
- Avaliar qualidade preditiva no COCO val2017:
      Precisão, Recall, mAP50, mAP75 e mAP50-95.
- Salvar resultados consolidados, latências brutas e gráfico em alta resolução.

Uso recomendado no Google Colab (Tesla T4):
    !pip install -U ultralytics psutil matplotlib pandas pyyaml
    !python main.py

Observação:
- O script baixa apenas o COCO val2017 (~1 GB) e os rótulos necessários,
  evitando baixar todo o COCO train/test.
"""

from __future__ import annotations

import gc
import json
import os
import platform
import random
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
import yaml
from ultralytics import YOLO, __version__ as ultralytics_version
from ultralytics.utils import ASSETS_URL, DATASETS_DIR, ROOT
from ultralytics.utils.downloads import download


# ============================================================
# CONFIGURAÇÃO DO EXPERIMENTO
# ============================================================

SEED = 42

# Todos os modelos são avaliados com o mesmo tamanho de entrada.
IMGSZ = 640

# Benchmark de latência/FPS.
BENCH_BATCH = 1
BENCHMARK_NUM_IMAGES = 100      # imagens distintas do COCO val2017
RUNS_PER_IMAGE = 10             # execuções temporizadas por imagem
WARMUP_RUNS = 10                # execuções não temporizadas antes do benchmark

# Validação de qualidade no COCO val2017 completo (5.000 imagens).
VAL_BATCH = 16

# Inferência.
CONF = 0.25
IOU = 0.70
HALF = False                    # FP32 para manter mesma precisão entre modelos

# Amostragem de recursos do sistema durante o benchmark.
RESOURCE_SAMPLE_INTERVAL_S = 0.05

# Saídas.
OUTPUT_DIR = Path("benchmark_outputs")
SUMMARY_CSV = OUTPUT_DIR / "yolo_benchmark_summary.csv"
RAW_LATENCY_CSV = OUTPUT_DIR / "yolo_benchmark_raw_latency.csv"
BENCH_IMAGES_TXT = OUTPUT_DIR / "benchmark_images.txt"
ENV_JSON = OUTPUT_DIR / "environment.json"
GRAPH_PNG = OUTPUT_DIR / "yolo_benchmark_results.png"
GRAPH_PDF = OUTPUT_DIR / "yolo_benchmark_results.pdf"
COCO_VAL_YAML = OUTPUT_DIR / "coco_val2017_only.yaml"

MODELS_CONFIG = {
    "YOLOv5m": "yolov5m.pt",
    "YOLOv8m": "yolov8m.pt",
    "YOLOv9m": "yolov9m.pt",
    "YOLOv10m": "yolov10m.pt",
    "YOLOv11m": "yolo11m.pt",
    "YOLOv12m": "yolo12m.pt",
    "YOLOv26m": "yolo26m.pt",
}


# ============================================================
# UTILITÁRIOS
# ============================================================

def set_reproducibility(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_device() -> tuple[str, torch.device, str]:
    """
    Retorna três valores diferentes para evitar incompatibilidade entre APIs:

      1. device_arg:
         argumento aceito por Ultralytics em predict()/val()
         ("0", "mps" ou "cpu");

      2. torch_device:
         torch.device válido para model.to()
         ("cuda:0", "mps" ou "cpu");

      3. device_label:
         rótulo legível para o relatório.

    A versão anterior passava a string "0" diretamente a model.to(), o que
    provoca RuntimeError: Invalid device string: '0' no PyTorch.
    """
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"GPU CUDA detectada: {name}")
        return "0", torch.device("cuda:0"), f"CUDA: {name}"

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("GPU Apple Silicon (MPS) detectada.")
        return "mps", torch.device("mps"), "MPS"

    print("GPU não detectada. Usando CPU.")
    return "cpu", torch.device("cpu"), "CPU"


def synchronize(device: str) -> None:
    if device == "0" and torch.cuda.is_available():
        torch.cuda.synchronize()


def collect_environment(device_label: str) -> dict:
    cuda_runtime = torch.version.cuda if torch.cuda.is_available() else None
    cudnn_version = (
        torch.backends.cudnn.version()
        if torch.cuda.is_available() and torch.backends.cudnn.is_available()
        else None
    )

    env = {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "ram_total_gb": round(psutil.virtual_memory().total / 1024**3, 3),
        "pytorch": torch.__version__,
        "cuda_runtime_pytorch": cuda_runtime,
        "cudnn": cudnn_version,
        "ultralytics": ultralytics_version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "device": device_label,
        "imgsz": IMGSZ,
        "bench_batch": BENCH_BATCH,
        "val_batch": VAL_BATCH,
        "half": HALF,
        "confidence_threshold": CONF,
        "iou_threshold": IOU,
        "warmup_runs": WARMUP_RUNS,
        "runs_per_image": RUNS_PER_IMAGE,
        "benchmark_num_images": BENCHMARK_NUM_IMAGES,
        "seed": SEED,
    }

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        env.update(
            {
                "gpu_name": props.name,
                "gpu_total_memory_gb": round(props.total_memory / 1024**3, 3),
                "gpu_compute_capability": f"{props.major}.{props.minor}",
            }
        )

    return env


class ResourceSampler:
    """
    Amostra recursos durante toda a fase temporizada.

    Métricas:
    - CPU do sistema (%)
    - CPU do processo Python (%; pode exceder 100% em máquinas multicore)
    - RAM do sistema (%)
    - RSS do processo Python (MB)
    """

    def __init__(self, interval_s: float = RESOURCE_SAMPLE_INTERVAL_S):
        self.interval_s = interval_s
        self.system_cpu = []
        self.process_cpu = []
        self.system_ram = []
        self.process_rss_mb = []
        self._stop_event = threading.Event()
        self._thread = None
        self._process = psutil.Process(os.getpid())

    def _sample_loop(self):
        # Inicializa contadores de cpu_percent().
        psutil.cpu_percent(interval=None)
        self._process.cpu_percent(interval=None)

        while not self._stop_event.is_set():
            self.system_cpu.append(psutil.cpu_percent(interval=None))
            self.process_cpu.append(self._process.cpu_percent(interval=None))
            self.system_ram.append(psutil.virtual_memory().percent)
            self.process_rss_mb.append(
                self._process.memory_info().rss / 1024**2
            )
            self._stop_event.wait(self.interval_s)

    def start(self):
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @staticmethod
    def _safe_mean(values):
        return float(np.mean(values)) if values else float("nan")

    @staticmethod
    def _safe_peak(values):
        return float(np.max(values)) if values else float("nan")

    def summary(self) -> dict:
        return {
            "cpu_system_mean_pct": self._safe_mean(self.system_cpu),
            "cpu_system_peak_pct": self._safe_peak(self.system_cpu),
            "cpu_process_mean_pct": self._safe_mean(self.process_cpu),
            "cpu_process_peak_pct": self._safe_peak(self.process_cpu),
            "ram_system_mean_pct": self._safe_mean(self.system_ram),
            "ram_system_peak_pct": self._safe_peak(self.system_ram),
            "ram_process_mean_mb": self._safe_mean(self.process_rss_mb),
            "ram_process_peak_mb": self._safe_peak(self.process_rss_mb),
        }


# ============================================================
# COCO VAL2017: APENAS VALIDAÇÃO
# ============================================================

def prepare_coco_val2017() -> tuple[Path, list[Path]]:
    """
    Baixa apenas:
      - rótulos COCO disponibilizados pela Ultralytics
      - imagens val2017 (~1 GB)

    Cria um YAML local apontando somente para o split val2017.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    datasets_dir = Path(DATASETS_DIR)
    coco_root = datasets_dir / "coco"
    images_dir = coco_root / "images"
    val_images_dir = images_dir / "val2017"
    labels_dir = coco_root / "labels" / "val2017"

    datasets_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    # Rótulos.
    #
    # Não usamos aqui download(..., unzip=True), pois a rotina da Ultralytics
    # pode pular a extração quando /content/datasets/coco já existe e não está
    # vazio. Isso foi exatamente o que apareceu no primeiro teste:
    # "Skipping ... unzip as destination directory .../coco is not empty".
    #
    # Em vez disso, baixamos o ZIP e fazemos a extração explicitamente.
    if not labels_dir.exists():
        print("\nBaixando rótulos COCO...")
        labels_zip = datasets_dir / "coco2017labels-segments.zip"
        labels_url = "https://ultralytics.com/assets/coco2017labels-segments.zip"

        if not labels_zip.exists():
            urllib.request.urlretrieve(labels_url, labels_zip)

        print("Extraindo rótulos COCO...")
        with zipfile.ZipFile(labels_zip, "r") as zf:
            zf.extractall(datasets_dir)

        try:
            labels_zip.unlink()
        except OSError:
            pass

    if not labels_dir.exists():
        raise FileNotFoundError(
            "Os rótulos COCO val2017 não foram encontrados após a extração: "
            f"{labels_dir}"
        )

    # Somente val2017.
    if not val_images_dir.exists():
        print("\nBaixando imagens COCO val2017...")
        download(
            ["http://images.cocodataset.org/zips/val2017.zip"],
            dir=images_dir,
            unzip=True,
            delete=True,
            threads=1,
        )

    if not val_images_dir.exists():
        raise FileNotFoundError(
            f"Diretório de validação não encontrado após download: {val_images_dir}"
        )

    # Lê nomes oficiais das classes do YAML instalado com Ultralytics.
    official_coco_yaml = Path(ROOT) / "cfg" / "datasets" / "coco.yaml"
    with open(official_coco_yaml, "r", encoding="utf-8") as f:
        official_cfg = yaml.safe_load(f)

    local_cfg = {
        "path": str(coco_root.resolve()),
        "train": "images/val2017",   # não usado; definido por compatibilidade
        "val": "images/val2017",
        "names": official_cfg["names"],
    }

    with open(COCO_VAL_YAML, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            local_cfg,
            f,
            allow_unicode=True,
            sort_keys=False,
        )

    image_paths = sorted(val_images_dir.glob("*.jpg"))

    if len(image_paths) < 5000:
        print(
            f"AVISO: foram encontradas {len(image_paths)} imagens em val2017 "
            "(o conjunto oficial possui 5.000)."
        )

    print(f"COCO val2017 disponível: {len(image_paths)} imagens.")
    print(f"YAML local: {COCO_VAL_YAML}")

    return COCO_VAL_YAML, image_paths


def choose_benchmark_images(all_images: list[Path]) -> list[Path]:
    if not all_images:
        raise RuntimeError("Nenhuma imagem disponível para benchmark.")

    n = min(BENCHMARK_NUM_IMAGES, len(all_images))
    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(all_images), size=n, replace=False)
    selected = [all_images[int(i)] for i in sorted(indices)]

    with open(BENCH_IMAGES_TXT, "w", encoding="utf-8") as f:
        for p in selected:
            f.write(str(p.resolve()) + "\n")

    print(
        f"Benchmark de desempenho: {len(selected)} imagens, "
        f"{RUNS_PER_IMAGE} execuções temporizadas por imagem, "
        f"{WARMUP_RUNS} warm-ups por modelo."
    )
    return selected


# ============================================================
# PERFIL DO MODELO
# ============================================================

def get_model_complexity(model: YOLO) -> dict:
    """
    Obtém camadas, parâmetros e GFLOPs para IMGSZ fixo.

    model.info() retorna:
      (layers, parameters, gradients, GFLOPs)
    """
    info = model.info(detailed=False, verbose=True, imgsz=IMGSZ)

    if info is None or len(info) != 4:
        raise RuntimeError("Não foi possível obter model.info().")

    layers, params, gradients, gflops = info

    return {
        "layers": int(layers),
        "parameters": int(params),
        "parameters_m": float(params) / 1e6,
        "gradients": int(gradients),
        "gflops": float(gflops),
    }


# ============================================================
# BENCHMARK DE DESEMPENHO
# ============================================================

def warmup_model(model: YOLO, image_path: Path, device: str) -> None:
    print(f"Warm-up: {WARMUP_RUNS} execuções...")
    for _ in range(WARMUP_RUNS):
        _ = model.predict(
            source=str(image_path),
            imgsz=IMGSZ,
            batch=BENCH_BATCH,
            conf=CONF,
            iou=IOU,
            device=device,
            half=HALF,
            verbose=False,
            save=False,
        )
    synchronize(device)


def benchmark_model(
    model: YOLO,
    model_name: str,
    image_paths: list[Path],
    device: str,
) -> tuple[dict, list[dict]]:
    """
    Mede latência end-to-end da chamada model.predict():
      pré-processamento + inferência + pós-processamento.

    O FPS médio é definido de forma coerente:
        FPS efetivo = N / soma(latências)
                    = 1000 / latência_média_ms

    O FPS de pico é:
        1000 / menor_latência_observada_ms
    """
    warmup_model(model, image_paths[0], device)

    if device == "0" and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        synchronize(device)

    sampler = ResourceSampler()
    sampler.start()

    raw_rows = []
    latencies_ms = []

    print("Iniciando fase temporizada...")

    total_measurements = len(image_paths) * RUNS_PER_IMAGE
    measurement_idx = 0

    with torch.inference_mode():
        for image_idx, image_path in enumerate(image_paths):
            for run_idx in range(RUNS_PER_IMAGE):
                synchronize(device)
                t0 = time.perf_counter()

                pred = model.predict(
                    source=str(image_path),
                    imgsz=IMGSZ,
                    batch=BENCH_BATCH,
                    conf=CONF,
                    iou=IOU,
                    device=device,
                    half=HALF,
                    verbose=False,
                    save=False,
                )

                synchronize(device)
                elapsed_s = time.perf_counter() - t0
                latency_ms = elapsed_s * 1000.0

                # Libera referência às predições antes da próxima rodada.
                del pred

                latencies_ms.append(latency_ms)
                raw_rows.append(
                    {
                        "model": model_name,
                        "image": image_path.name,
                        "image_path": str(image_path),
                        "image_index": image_idx,
                        "run": run_idx + 1,
                        "latency_ms": latency_ms,
                        "instantaneous_fps": 1000.0 / latency_ms,
                    }
                )

                measurement_idx += 1
                if measurement_idx % 100 == 0 or measurement_idx == total_measurements:
                    print(
                        f"  {model_name}: {measurement_idx}/{total_measurements} "
                        "medições concluídas"
                    )

    sampler.stop()
    resource_metrics = sampler.summary()

    lat = np.asarray(latencies_ms, dtype=np.float64)

    latency_mean_ms = float(np.mean(lat))
    latency_std_ms = float(np.std(lat, ddof=1)) if len(lat) > 1 else 0.0
    latency_median_ms = float(np.median(lat))
    latency_p95_ms = float(np.percentile(lat, 95))
    latency_min_ms = float(np.min(lat))
    latency_max_ms = float(np.max(lat))

    # Definição corrigida e coerente com a latência média.
    fps_effective = 1000.0 / latency_mean_ms
    fps_peak = 1000.0 / latency_min_ms

    # IC95% para a média da latência (aproximação normal; n é grande).
    se = latency_std_ms / np.sqrt(len(lat)) if len(lat) > 1 else 0.0
    latency_ci95_low_ms = latency_mean_ms - 1.96 * se
    latency_ci95_high_ms = latency_mean_ms + 1.96 * se

    metrics = {
        "n_images_benchmark": len(image_paths),
        "runs_per_image": RUNS_PER_IMAGE,
        "n_timed_inferences": len(lat),
        "warmup_runs": WARMUP_RUNS,
        "imgsz": IMGSZ,
        "bench_batch": BENCH_BATCH,
        "half": HALF,
        "latency_mean_ms": latency_mean_ms,
        "latency_std_ms": latency_std_ms,
        "latency_median_ms": latency_median_ms,
        "latency_p95_ms": latency_p95_ms,
        "latency_min_ms": latency_min_ms,
        "latency_max_ms": latency_max_ms,
        "latency_ci95_low_ms": latency_ci95_low_ms,
        "latency_ci95_high_ms": latency_ci95_high_ms,
        "fps_effective": fps_effective,
        "fps_peak": fps_peak,
        **resource_metrics,
    }

    if device == "0" and torch.cuda.is_available():
        metrics["vram_allocated_peak_mb"] = (
            torch.cuda.max_memory_allocated(0) / 1024**2
        )
        metrics["vram_reserved_peak_mb"] = (
            torch.cuda.max_memory_reserved(0) / 1024**2
        )
    else:
        metrics["vram_allocated_peak_mb"] = float("nan")
        metrics["vram_reserved_peak_mb"] = float("nan")

    return metrics, raw_rows


# ============================================================
# VALIDAÇÃO DE QUALIDADE
# ============================================================

def validate_model(
    model: YOLO,
    model_name: str,
    coco_yaml: Path,
    device: str,
) -> dict:
    print(
        f"\nValidação de qualidade de {model_name} no COCO val2017 "
        f"(imgsz={IMGSZ}, batch={VAL_BATCH})..."
    )

    metrics = model.val(
        data=str(coco_yaml),
        split="val",
        imgsz=IMGSZ,
        batch=VAL_BATCH,
        device=device,
        half=HALF,
        conf=0.001,  # padrão apropriado para cálculo de curvas/AP
        iou=0.70,
        plots=False,
        save_json=False,
        verbose=False,
        project=str(OUTPUT_DIR / "validation_runs"),
        name=model_name,
        exist_ok=True,
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    speed = getattr(metrics, "speed", {}) or {}

    return {
        "precision_mean": precision,
        "recall_mean": recall,
        "f1_from_mean_pr": f1,
        "map50": float(metrics.box.map50),
        "map75": float(metrics.box.map75),
        "map50_95": float(metrics.box.map),
        "val_preprocess_ms_per_image": float(speed.get("preprocess", np.nan)),
        "val_inference_ms_per_image": float(speed.get("inference", np.nan)),
        "val_postprocess_ms_per_image": float(speed.get("postprocess", np.nan)),
    }


# ============================================================
# GRÁFICOS
# ============================================================

def _annotate_bars(ax, bars, fmt="{:.1f}", fontsize=8):
    for bar in bars:
        height = bar.get_height()
        if np.isfinite(height):
            ax.annotate(
                fmt.format(height),
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=fontsize,
            )


def generate_graph(summary_df: pd.DataFrame, device_label: str) -> None:
    """
    Painel 3x3 em alta resolução.

    Corrige o título antigo "v5 -> v12" para "v5 -> v26" e inclui VRAM,
    complexidade e qualidade preditiva.
    """
    df = summary_df.copy()
    names = df["model"].tolist()
    x = np.arange(len(names))
    width = 0.36

    fig, axes = plt.subplots(3, 3, figsize=(19, 15))
    fig.suptitle(
        f"Benchmark YOLO v5 → v26 (variante m) | {device_label} | imgsz={IMGSZ}",
        fontsize=16,
        fontweight="bold",
    )

    # 1) FPS efetivo e pico
    ax = axes[0, 0]
    b1 = ax.bar(x - width / 2, df["fps_effective"], width, label="FPS efetivo")
    b2 = ax.bar(x + width / 2, df["fps_peak"], width, label="FPS pico")
    ax.set_title("Throughput")
    ax.set_ylabel("FPS")
    ax.set_xticks(x, names, rotation=30, ha="right")
    ax.legend()
    _annotate_bars(ax, b1)
    _annotate_bars(ax, b2)

    # 2) Latência média ± DP
    ax = axes[0, 1]
    b = ax.bar(
        x,
        df["latency_mean_ms"],
        yerr=df["latency_std_ms"],
        capsize=4,
    )
    ax.set_title("Latência end-to-end")
    ax.set_ylabel("ms / imagem")
    ax.set_xticks(x, names, rotation=30, ha="right")
    _annotate_bars(ax, b, "{:.1f}")

    # 3) CPU e RAM do sistema
    ax = axes[0, 2]
    b1 = ax.bar(
        x - width / 2,
        df["cpu_system_mean_pct"],
        width,
        label="CPU média",
    )
    b2 = ax.bar(
        x + width / 2,
        df["ram_system_mean_pct"],
        width,
        label="RAM média",
    )
    ax.set_title("Uso de CPU e RAM do sistema")
    ax.set_ylabel("%")
    ax.set_xticks(x, names, rotation=30, ha="right")
    ax.legend()
    _annotate_bars(ax, b1)
    _annotate_bars(ax, b2)

    # 4) VRAM pico
    ax = axes[1, 0]
    b = ax.bar(x, df["vram_allocated_peak_mb"])
    ax.set_title("Pico de VRAM alocada")
    ax.set_ylabel("MB")
    ax.set_xticks(x, names, rotation=30, ha="right")
    _annotate_bars(ax, b, "{:.0f}")

    # 5) Parâmetros
    ax = axes[1, 1]
    b = ax.bar(x, df["parameters_m"])
    ax.set_title("Número de parâmetros")
    ax.set_ylabel("Milhões")
    ax.set_xticks(x, names, rotation=30, ha="right")
    _annotate_bars(ax, b, "{:.1f}")

    # 6) GFLOPs
    ax = axes[1, 2]
    b = ax.bar(x, df["gflops"])
    ax.set_title(f"Complexidade computacional (imgsz={IMGSZ})")
    ax.set_ylabel("GFLOPs")
    ax.set_xticks(x, names, rotation=30, ha="right")
    _annotate_bars(ax, b, "{:.1f}")

    # 7) mAP
    ax = axes[2, 0]
    w = 0.25
    b1 = ax.bar(x - w, df["map50"], w, label="mAP50")
    b2 = ax.bar(x, df["map75"], w, label="mAP75")
    b3 = ax.bar(x + w, df["map50_95"], w, label="mAP50-95")
    ax.set_title("Qualidade preditiva — COCO val2017")
    ax.set_ylabel("mAP")
    ax.set_ylim(0, 1)
    ax.set_xticks(x, names, rotation=30, ha="right")
    ax.legend()
    _annotate_bars(ax, b1, "{:.3f}", 7)
    _annotate_bars(ax, b2, "{:.3f}", 7)
    _annotate_bars(ax, b3, "{:.3f}", 7)

    # 8) Precisão e Recall
    ax = axes[2, 1]
    b1 = ax.bar(
        x - width / 2,
        df["precision_mean"],
        width,
        label="Precisão",
    )
    b2 = ax.bar(
        x + width / 2,
        df["recall_mean"],
        width,
        label="Recall",
    )
    ax.set_title("Precisão e Recall — COCO val2017")
    ax.set_ylabel("Valor")
    ax.set_ylim(0, 1)
    ax.set_xticks(x, names, rotation=30, ha="right")
    ax.legend()
    _annotate_bars(ax, b1, "{:.3f}", 7)
    _annotate_bars(ax, b2, "{:.3f}", 7)

    # 9) Protocolo experimental
    ax = axes[2, 2]
    ax.axis("off")
    protocol_text = (
        "Protocolo experimental\n\n"
        f"Entrada: {IMGSZ}×{IMGSZ}\n"
        f"Batch (benchmark): {BENCH_BATCH}\n"
        f"Imagens benchmark: {BENCHMARK_NUM_IMAGES}\n"
        f"Repetições/imagem: {RUNS_PER_IMAGE}\n"
        f"Warm-up/modelo: {WARMUP_RUNS}\n"
        f"Precisão numérica: {'FP16' if HALF else 'FP32'}\n"
        "Qualidade: COCO val2017 (5.000 imagens)\n"
        f"Batch validação: {VAL_BATCH}\n\n"
        "FPS efetivo = 1000 / latência média (ms)"
    )
    ax.text(
        0.05,
        0.95,
        protocol_text,
        va="top",
        ha="left",
        fontsize=11,
        family="monospace",
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(GRAPH_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(GRAPH_PDF, bbox_inches="tight")
    plt.close(fig)

    print(f"Gráfico PNG salvo em: {GRAPH_PNG}")
    print(f"Gráfico PDF salvo em: {GRAPH_PDF}")


# ============================================================
# RANKING / SAÍDA
# ============================================================

def print_ranking(df: pd.DataFrame) -> None:
    cols = [
        "model",
        "fps_effective",
        "fps_peak",
        "latency_mean_ms",
        "latency_std_ms",
        "cpu_system_mean_pct",
        "ram_system_mean_pct",
        "vram_allocated_peak_mb",
        "parameters_m",
        "gflops",
        "precision_mean",
        "recall_mean",
        "map50",
        "map50_95",
    ]

    ranked = df.sort_values("fps_effective", ascending=False)[cols].copy()

    print("\n" + "=" * 120)
    print("RANKING POR FPS EFETIVO (maior = melhor)")
    print("=" * 120)
    print(
        ranked.to_string(
            index=False,
            formatters={
                "fps_effective": "{:.2f}".format,
                "fps_peak": "{:.2f}".format,
                "latency_mean_ms": "{:.2f}".format,
                "latency_std_ms": "{:.2f}".format,
                "cpu_system_mean_pct": "{:.2f}".format,
                "ram_system_mean_pct": "{:.2f}".format,
                "vram_allocated_peak_mb": "{:.1f}".format,
                "parameters_m": "{:.2f}".format,
                "gflops": "{:.2f}".format,
                "precision_mean": "{:.4f}".format,
                "recall_mean": "{:.4f}".format,
                "map50": "{:.4f}".format,
                "map50_95": "{:.4f}".format,
            },
        )
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_reproducibility()

    device, torch_device, device_label = detect_device()
    print(f"Dispositivo selecionado: {device_label}\n")

    env = collect_environment(device_label)
    with open(ENV_JSON, "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2, ensure_ascii=False)

    print("Ambiente computacional:")
    print(json.dumps(env, indent=2, ensure_ascii=False))

    coco_yaml, all_val_images = prepare_coco_val2017()
    benchmark_images = choose_benchmark_images(all_val_images)

    summary_rows = []
    all_raw_rows = []

    for model_name, weight in MODELS_CONFIG.items():
        print("\n" + "=" * 72)
        print(f"MODELO: {model_name}")
        print(f"PESO:   {weight}")
        print("=" * 72)

        try:
            model = YOLO(weight)
            model.to(torch_device)

            # Fusão Conv+BN para inferência, aplicada igualmente a todos.
            # Isso também aproxima parâmetros/GFLOPs das especificações publicadas.
            try:
                model.fuse()
            except Exception as e:
                print(f"AVISO: fuse() não aplicado em {model_name}: {e}")

            complexity = get_model_complexity(model)

            perf, raw_rows = benchmark_model(
                model=model,
                model_name=model_name,
                image_paths=benchmark_images,
                device=device,
            )

            quality = validate_model(
                model=model,
                model_name=model_name,
                coco_yaml=coco_yaml,
                device=device,
            )

            row = {
                "model": model_name,
                "weight": weight,
                **complexity,
                **perf,
                **quality,
            }
            summary_rows.append(row)
            all_raw_rows.extend(raw_rows)

            # Salva incrementalmente: se o Colab cair, resultados anteriores permanecem.
            pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)
            pd.DataFrame(all_raw_rows).to_csv(RAW_LATENCY_CSV, index=False)

            print("\nResumo do modelo:")
            for key, value in row.items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.6f}")
                else:
                    print(f"  {key}: {value}")

        except Exception as e:
            print(f"\n[ERRO] Falha ao avaliar {model_name}: {type(e).__name__}: {e}")
            print("O benchmark continuará com os demais modelos.")

        finally:
            try:
                del model
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not summary_rows:
        raise RuntimeError("Nenhum modelo foi avaliado com sucesso.")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_CSV, index=False)
    pd.DataFrame(all_raw_rows).to_csv(RAW_LATENCY_CSV, index=False)

    generate_graph(summary_df, device_label)
    print_ranking(summary_df)

    print("\nArquivos gerados:")
    print(f"  - {SUMMARY_CSV}")
    print(f"  - {RAW_LATENCY_CSV}")
    print(f"  - {BENCH_IMAGES_TXT}")
    print(f"  - {ENV_JSON}")
    print(f"  - {GRAPH_PNG}")
    print(f"  - {GRAPH_PDF}")
    print(f"  - {COCO_VAL_YAML}")


if __name__ == "__main__":
    main()
