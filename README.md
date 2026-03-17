# YOLO Inference Benchmark (v5 → v26) — Variant **m**

Este projeto apresenta um **benchmark de desempenho de inferência** para diferentes versões do YOLO utilizando a variante **m (medium)**.
O objetivo é comparar **velocidade de inferência, FPS, uso de CPU, RAM e VRAM** utilizando **as mesmas imagens de teste e o mesmo hardware**.

O experimento utiliza a biblioteca **Ultralytics** e pode ser executado em **CPU ou GPU**, sendo ideal para execução no **Google Colab com GPU**.

---

# Objetivo

Avaliar e comparar o desempenho de inferência entre diferentes versões do YOLO:

* YOLOv5m
* YOLOv8m
* YOLOv9m
* YOLOv10m
* YOLOv11m
* YOLOv12m
* YOLOv26m

O benchmark mede:

* tempo médio de inferência
* FPS médio
* FPS pico
* uso médio de CPU
* uso médio de RAM
* uso de VRAM (quando GPU CUDA está disponível)

---

# Imagens utilizadas

O experimento baixa automaticamente imagens públicas da internet:

* [https://ultralytics.com/images/bus.jpg](https://ultralytics.com/images/bus.jpg)
* [https://ultralytics.com/images/zidane.jpg](https://ultralytics.com/images/zidane.jpg)
* [https://images.unsplash.com/photo-1518791841217-8f162f1e1131](https://images.unsplash.com/photo-1518791841217-8f162f1e1131)

Essas imagens são usadas para garantir um **cenário realista de detecção de objetos**.

---

# Métricas coletadas

Para cada modelo são calculadas as seguintes métricas:

**Tempo de inferência**

* tempo médio de execução da rede para cada imagem.

**FPS médio**

* frames processados por segundo.

**FPS pico**

* maior valor de FPS observado.

**Uso de CPU**

* média de utilização do processador durante inferência.

**Uso de RAM**

* percentual médio de memória do sistema.

**VRAM**

* memória máxima da GPU utilizada (quando disponível).

---

# Estrutura do experimento

O benchmark executa:

* múltiplas imagens
* múltiplas execuções por imagem

Isso reduz ruído estatístico e produz medições mais estáveis.

```python
RUNS_PER_IMAGE = 3
```

Cada imagem é executada **3 vezes** por modelo.

---

# Gráficos gerados

O script gera automaticamente um painel com quatro análises:

1. FPS médio com desvio padrão
2. FPS pico
3. Tempo médio de inferência
4. Uso de CPU e RAM

O resultado é salvo em:

```
yolo_benchmark_results.png
```

---

# Execução no Google Colab

### 1 — Instalar dependências

```bash
pip install ultralytics
pip install psutil
```

---

### 2 — Executar o script

Basta rodar:

```bash
python benchmark_yolo.py
```

---

# Saída esperada

Exemplo de saída no terminal:

```
Modelo : YOLOv8m
img0.jpg | tempo=0.0123s | FPS=81.2
img1.jpg | tempo=0.0119s | FPS=83.6
img2.jpg | tempo=0.0121s | FPS=82.5

FPS médio  : 82.4 +/- 1.2
FPS pico   : 83.6
Tempo médio: 0.0121s
CPU médio  : 18.3%
RAM médio  : 34.1%
VRAM pico  : 412 MB
```

---

# Ranking final

Ao final da execução é exibido um **ranking de desempenho baseado em FPS médio**.

Exemplo:

```
#   Modelo        | FPS medio | FPS pico | Tempo (s)
1   YOLOv10m      |   120.4   |  130.2   | 0.0082
2   YOLOv9m       |   110.7   |  118.3   | 0.0090
3   YOLOv8m       |    82.4   |   83.6   | 0.0121
```

---

# Requisitos

Python 3.9+

Bibliotecas:

* ultralytics
* torch
* matplotlib
* numpy
* psutil
* requests

---

# Hardware recomendado

Para resultados mais consistentes:

* GPU NVIDIA (CUDA)
* pelo menos 8GB de RAM
* Python com suporte a PyTorch CUDA

---

# Observação importante

Nem todas as versões do YOLO possuem **pesos oficiais disponíveis publicamente**.
Caso um peso não esteja disponível, o script exibirá:

```
[ERRO] Nao foi possivel carregar modelo
```

Nesse caso basta remover o modelo do dicionário `models_config`.

---

# Possíveis extensões

Este benchmark pode ser expandido para incluir:

* comparação **mAP vs tempo**
* consumo energético
* análise de latência
* comparação entre **YOLO nano, small, medium e large**
* avaliação com **datasets completos (COCO, VOC)**

---

# Licença

Este projeto é fornecido para fins **educacionais e de pesquisa**.

---

# Autor

Projeto desenvolvido para **benchmark experimental de detectores YOLO** em ambientes Python e Google Colab.
