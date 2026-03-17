import time
import requests
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
import psutil
import torch
import os

# -----------------------------
# Detectar dispositivo
# -----------------------------
if torch.cuda.is_available():
    DEVICE = "cuda"
    print(f"GPU detectada: {torch.cuda.get_device_name(0)}")
elif torch.backends.mps.is_available():
    DEVICE = "mps"
    print("GPU Apple Silicon (MPS) detectada.")
else:
    DEVICE = "cpu"
    print("Nenhuma GPU detectada. Usando CPU.")

print(f"Dispositivo selecionado: {DEVICE}\n")

# -----------------------------
# Baixar imagens do Ultralytics
# -----------------------------
urls = [
    "https://ultralytics.com/images/bus.jpg",
    "https://ultralytics.com/images/zidane.jpg",
    "https://images.unsplash.com/photo-1518791841217-8f162f1e1131",
    #"https://ultralytics.com/images/sports.jpg",
    #"https://ultralytics.com/images/coco-1.jpg",
    #"https://ultralytics.com/images/horses.jpg",
]

image_paths = []
for i, url in enumerate(urls):
    path = f"img{i}.jpg"
    print(f"Baixando {url} ...")
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
        image_paths.append(path)
        print(f"  Salvo em {path}")
    except Exception as e:
        print(f"  Erro ao baixar {url}: {e}")

print(f"\nTotal de imagens: {len(image_paths)}\n")

# -----------------------------
# Modelos YOLO v5 até v12
# -----------------------------
models_config = {
    "YOLOv5m":  "yolov5m.pt",
    "YOLOv8m":  "yolov8m.pt",
    "YOLOv9m":  "yolov9m.pt",
    "YOLOv10m": "yolov10m.pt",
    "YOLOv11m": "yolo11m.pt",
    "YOLOv12m": "yolo12m.pt",
    "YOLOv26m": "yolo26m.pt",
}

RUNS_PER_IMAGE = 3  # rodadas por imagem para estabilizar medicao

# -----------------------------
# Benchmark
# -----------------------------
results_summary = {}

for name, weight in models_config.items():
    print(f"\n{'='*45}")
    print(f"  Modelo : {name}")
    print(f"  Peso   : {weight}")
    print(f"{'='*45}")

    try:
        model = YOLO(weight)
        model.to(DEVICE)
    except Exception as e:
        print(f"  [ERRO] Nao foi possivel carregar {weight}: {e}")
        continue

    all_times = []
    all_fps   = []
    all_cpu   = []
    all_ram   = []

    for img_path in image_paths:
        run_times = []

        for _ in range(RUNS_PER_IMAGE):
            cpu_before = psutil.cpu_percent(interval=None)
            ram_before = psutil.virtual_memory().percent

            # sincroniza GPU antes de medir tempo
            if DEVICE == "cuda":
                torch.cuda.synchronize()

            t0 = time.perf_counter()
            model(img_path, verbose=False, device=DEVICE)

            if DEVICE == "cuda":
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - t0

            cpu_after = psutil.cpu_percent(interval=None)
            ram_after = psutil.virtual_memory().percent

            run_times.append(elapsed)
            all_cpu.append((cpu_before + cpu_after) / 2)
            all_ram.append((ram_before + ram_after) / 2)

        mean_time = np.mean(run_times)
        fps       = 1.0 / mean_time

        all_times.append(mean_time)
        all_fps.append(fps)

        print(f"  {img_path:12s} | tempo={mean_time:.4f}s | FPS={fps:.1f}")

    results_summary[name] = {
        "time_mean": np.mean(all_times),
        "time_std":  np.std(all_times),
        "fps_mean":  np.mean(all_fps),
        "fps_std":   np.std(all_fps),
        "fps_peak":  np.max(all_fps),
        "cpu_mean":  np.mean(all_cpu),
        "ram_mean":  np.mean(all_ram),
    }

    r = results_summary[name]
    print(f"\n  >> FPS medio  : {r['fps_mean']:.1f} +/- {r['fps_std']:.1f}")
    print(f"  >> FPS pico   : {r['fps_peak']:.1f}")
    print(f"  >> Tempo medio: {r['time_mean']:.4f}s +/- {r['time_std']:.4f}s")
    print(f"  >> CPU medio  : {r['cpu_mean']:.1f}%")
    print(f"  >> RAM medio  : {r['ram_mean']:.1f}%")
    if DEVICE == "cuda":
        vram_used = torch.cuda.max_memory_allocated() / 1024**2
        results_summary[name]["vram_mb"] = vram_used
        torch.cuda.reset_peak_memory_stats()
        print(f"  >> VRAM pico  : {vram_used:.1f} MB")

# -----------------------------
# Ranking final
# -----------------------------
model_names = list(results_summary.keys())

print("\n\n========== RANKING - FPS MEDIO (maior = melhor) ==========")
ranked = sorted(results_summary.items(), key=lambda x: x[1]["fps_mean"], reverse=True)
header = f"{'#':<3} {'Modelo':<12} | {'FPS medio':>10} | {'FPS pico':>9} | {'Tempo (s)':>10} | {'CPU %':>7} | {'RAM %':>7}"
if DEVICE == "cuda":
    header += f" | {'VRAM (MB)':>10}"
print(header)
print("-" * (65 + (13 if DEVICE == 'cuda' else 0)))
for rank, (m, r) in enumerate(ranked, 1):
    row = f"{rank:<3} {m:<12} | {r['fps_mean']:>10.1f} | {r['fps_peak']:>9.1f} | {r['time_mean']:>10.4f} | {r['cpu_mean']:>7.1f} | {r['ram_mean']:>7.1f}"
    if DEVICE == "cuda":
        row += f" | {r.get('vram_mb', 0):>10.1f}"
    print(row)

# -----------------------------
# Graficos
# -----------------------------
fps_means  = [results_summary[m]["fps_mean"]  for m in model_names]
fps_stds   = [results_summary[m]["fps_std"]   for m in model_names]
fps_peaks  = [results_summary[m]["fps_peak"]  for m in model_names]
time_means = [results_summary[m]["time_mean"] for m in model_names]
time_stds  = [results_summary[m]["time_std"]  for m in model_names]
cpu_means  = [results_summary[m]["cpu_mean"]  for m in model_names]
ram_means  = [results_summary[m]["ram_mean"]  for m in model_names]

colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948"]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(f"Benchmark YOLO v5 -> v12  (variante m) | dispositivo: {DEVICE.upper()}", fontsize=14, fontweight="bold")

# --- FPS medio com desvio padrao ---
axes[0, 0].bar(model_names, fps_means, yerr=fps_stds, color=colors,
               capsize=5, error_kw={"elinewidth": 1.5})
axes[0, 0].set_title("FPS Medio (+/- desvio padrao)")
axes[0, 0].set_ylabel("FPS")
for i, v in enumerate(fps_means):
    axes[0, 0].text(i, v + fps_stds[i] + 0.3, f"{v:.1f}", ha="center", fontsize=9)

# --- FPS pico ---
axes[0, 1].bar(model_names, fps_peaks, color=colors)
axes[0, 1].set_title("FPS Pico")
axes[0, 1].set_ylabel("FPS")
for i, v in enumerate(fps_peaks):
    axes[0, 1].text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=9)

# --- Tempo de inferencia medio ---
axes[1, 0].bar(model_names, time_means, yerr=time_stds, color=colors,
               capsize=5, error_kw={"elinewidth": 1.5})
axes[1, 0].set_title("Tempo de Inferencia Medio (+/- desvio padrao)")
axes[1, 0].set_ylabel("Tempo (s)")
for i, v in enumerate(time_means):
    axes[1, 0].text(i, v + time_stds[i] + 0.001, f"{v:.4f}s", ha="center", fontsize=9)

# --- CPU e RAM ---
x = np.arange(len(model_names))
width = 0.35
axes[1, 1].bar(x - width/2, cpu_means, width, label="CPU %", color="#4e79a7")
axes[1, 1].bar(x + width/2, ram_means, width, label="RAM %", color="#f28e2b")
axes[1, 1].set_title("Uso de CPU e RAM")
axes[1, 1].set_ylabel("%")
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(model_names)
axes[1, 1].legend()

plt.tight_layout()
plt.savefig("yolo_benchmark_results.png", dpi=150)
plt.show()
print("\nGrafico salvo em yolo_benchmark_results.png")
