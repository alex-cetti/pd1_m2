# Projeto M2 — Segmentação de Grãos Agrícolas
**Disciplina:** Processamento de Imagens  
**Professor:** Felipe Viel  
**Universidade do Vale do Itajaí — Ciência da Computação**

---

## 1. Identificação

- **Dataset:** Segmentação de Grãos Agrícolas ([Kaggle](https://www.kaggle.com/datasets/ddsssss/seed-images))
- **Objetivo:** Separar automaticamente grãos individuais de imagens adquiridas sobre fundo uniforme, gerando máscara binária (1 = grão, 0 = fundo).

---

## 2. Enunciado do Problema

Dado um conjunto de imagens de grãos (sementes do tipo arroz) dispostos sobre um container circular de vidro com fundo verde, o sistema deve:

- Gerar uma máscara binária identificando cada pixel como grão ou fundo.
- Separar grãos individuais, mesmo quando tocando.
- Ser robusto a reflexos no vidro, variação de iluminação e grãos de tamanhos/orientações variadas.

**Métricas exigidas:** IoU, Dice Coefficient e contagem de segmentos.

---

## 3. Pipeline Implementado

```
Imagem BGR original
        ↓
1. PRÉ-PROCESSAMENTO
   crop (500:1600, 50:1080) + resize (320×320) + BGR→HSV
        ↓
2. DOMÍNIO DE FREQUÊNCIA
   Passa-Baixa Gaussiano no canal V (radius=40)
   Reconstrói HSV: H e S intactos, V suavizado
        ↓
3. SEGMENTAÇÃO POR COR (inRange)
   Isola pixels laranjas no espaço HSV
   H∈[5,25], S∈[150,255], V∈[80,255]
        ↓
4. REMOÇÃO DO CONTAINER (HoughCircles)
   Detecta o círculo do vidro via canal S do HSV
   Remove tudo fora do container
        ↓
5. MORFOLOGIA MATEMÁTICA (from scratch)
   Abertura (circulo 3×3) → remove ruído
   Erosão  (circulo 3×3) → separa grãos tocando
        ↓
6. SLIC — SUPERPIXELS (from scratch)
   200 superpixels, m=10, 10 iterações
   Classifica cada superpixel pela sobreposição com máscara morfológica (threshold=50%)
        ↓
7. WATERSHED
   Distance Transform + erosão como marcadores
   Separa grãos que ainda estão tocando após SLIC
        ↓
8. AVALIAÇÃO
   IoU e Dice vs gabarito XML
```

---

## 4. Justificativa de Cada Etapa

### 4.1 Pré-processamento
- **Crop:** as imagens originais (~2945×1762px) têm margens desnecessárias. O recorte (500:1600, 50:1080) centraliza o container circular.
- **Resize para 320×320:** padroniza o tamanho para todas as imagens; reduz custo computacional do SLIC (implementado em loops Python).
- **BGR→HSV:** o espaço HSV separa informação de cor (H) de brilho (V), permitindo filtragem de frequência no V sem afetar a cor.

### 4.2 Filtragem no Domínio da Frequência
- **Canal escolhido:** V (brilho), pois reflete os artefatos de iluminação (reflexos no vidro, variação de brilho).
- **Filtro:** Passa-Baixa Gaussiano. Suaviza ruído de alta frequência (reflexos pontuais, compressão JPEG) preservando as regiões homogêneas dos grãos.
- **Por que não passa-alta:** o H já oferece separação natural laranja vs verde; passa-alta enfatizaria bordas onde o H é inconsistente.
- **Radius=40:** para 320×320px, grãos têm ~40–80px de largura (estruturas de baixa frequência). Radius 40 corta apenas ruído fino sem borrar bordas.
- **H e S intactos:** a informação de cor não é alterada, garantindo que o inRange posterior funcione corretamente.

### 4.3 Segmentação por Cor (inRange)
- **Por que HSV e não RGB/LAB:** o H (hue) é invariante a iluminação. Laranja ocupa H∈[5,25] em OpenCV (0–179), independente do brilho.
- **S_min=150:** exclui pixels de baixa saturação (reflexos especulares no vidro, que têm cor mas sem saturação real).
- **Fundo verde:** H∈[35,85] — completamente fora do range laranja, separação natural e robusta.

### 4.4 Remoção do Container (HoughCircles)
- **Problema:** a borda do vidro circular aparecia parcialmente no range do inRange (reflexos laranjos na borda).
- **Canal S para o Hough:** o vidro tem baixa saturação comparado ao fundo verde e aos grãos — o canal S destaca a borda circular melhor que o grayscale BGR.
- **Fallback:** se o Hough não detectar o círculo, retorna máscara cheia (sem corte) para não perder imagens.
- **Offset +15:** garante que grãos próximos à borda não sejam cortados pela máscara.

### 4.5 Morfologia Matemática (from scratch)
Implementação própria em [functions.py](functions.py): `erosao`, `dilatacao`, `abertura`, `fechamento`, `criar_kernel`.

- **Abertura (erosão + dilatação, kernel circulo 3×3):** remove pequenos ruídos brancos (pixels isolados que passaram no inRange mas não são grãos).
- **Erosão (kernel circulo 3×3):** encolhe as regiões brancas, separando grãos que estavam tocando. Não usamos fechamento pois ele dilata primeiro, piorando a separação.
- **Por que não fechamento aqui:** fechamento = dilatação + erosão. A dilatação inicial expande grãos próximos, fundindo-os antes da erosão corrigi-los.

### 4.6 SLIC — Superpixels (from scratch)
Implementação própria em [functions.py](functions.py): `slic`, `classificar_superpixels`.

- **Entrada:** imagem HSV reconstruída (3 canais, colorida) — o SLIC usa similaridade de cor + proximidade espacial.
- **200 superpixels:** cada grão (~40–80px) fica coberto por múltiplos superpixels, dando contornos mais suaves que pixel-a-pixel.
- **m=10:** compacidade moderada. Valores menores = superpixels se adaptam mais à cor (melhor para bordas de grão). Valores maiores = mais quadrados (pior para grãos alongados).
- **Classificação:** superpixel com >50% dos pixels na máscara morfológica → rotulado como grão.
- **Resultado:** máscara com contornos refinados pelos limites naturais de cor.

### 4.7 Watershed
- **Algoritmo:** `cv2.watershed` com marcadores gerados por Distance Transform.
- **`cv2.distanceTransform`:** calcula a distância de cada pixel branco ao fundo. Picos = centros dos grãos.
- **Threshold 40 % do máximo:** separa marcadores (sure foreground) robustos a grãos de tamanhos variados.
- **`cv2.connectedComponents`:** rotula cada blob do sure foreground como um marcador individual (um grão).
- **Regiões desconhecidas:** área entre `sure_bg` (dilatação leve da máscara) e `sure_fg` → watershed decide o contorno.
- **Por que não threshold relativo no dist.max:** falha quando um cluster grande eleva o máximo global, fazendo grãos individuais ficarem abaixo do threshold e desaparecerem sem marcador.

---

## 5. Parâmetros Principais

| Etapa | Parâmetro | Valor | Justificativa |
|---|---|---|---|
| Frequência | radius | 40 | Grãos ~40–80px; corta ruído sem borrar formas |
| inRange | H | [5, 25] | Range laranja no OpenCV (0–179) |
| inRange | S_min | 150 | Exclui reflexos de baixa saturação |
| Hough | param2 | 25 | Contraste moderado do vidro no canal S |
| Hough | offset raio | +15 | Evita cortar grãos na borda |
| Morfologia abertura | kernel | circulo 3×3 | Remove ruído mínimo sem afetar grãos |
| Morfologia erosão | kernel | circulo 3×3 | Separa grãos sem perder área significativa |
| SLIC | num_superpixels | 200 | Cobertura suficiente para ~50 grãos por imagem |
| SLIC | m | 10 | Balanço cor/espacial adequado para grãos alongados |

---

## 6. Implementações From Scratch

Conforme exigido pelo enunciado, as seguintes funções foram implementadas sem uso de funções prontas:

**Morfologia** (`functions.py`):
- `criar_kernel` — quadrado, cruz, círculo, retângulo
- `erosao` — percorre pixel a pixel com kernel
- `dilatacao` — percorre pixel a pixel com kernel
- `abertura` — erosão + dilatação
- `fechamento` — dilatação + erosão

**Segmentação** (`functions.py`):
- `slic` — SLIC completo com atualização iterativa de clusters
- `_slic_initialize_clusters` — inicialização em grade
- `_slic_distance` — distância composta (cor + espacial)
- `classificar_superpixels` — rotula superpixels por sobreposição com máscara

**Watershed** (`pipeline_v2.ipynb` — via `cv2`):
- `cv2.distanceTransform` — distância ao fundo (marcadores)
- `cv2.connectedComponents` — rotula cada marcador como grão individual
- `cv2.watershed` — separação final dos grãos tocando

---

## 7. Problemas Encontrados e Discussão Crítica

### 7.1 Grãos perdidos no Watershed
**Causa:** threshold relativo `0.6 * dist.max()` — clusters grandes elevam o máximo global, fazendo grãos individuais não atingirem o threshold e ficarem sem marcador.  
**Solução adotada:** erosão iterativa como marcadores (mais robusto para objetos de tamanho variável).

### 7.2 Grãos fragmentados
**Causa:** grãos alongados (tipo arroz) têm dois picos no Distance Transform (um em cada extremidade).  
**Solução adotada:** erosão mais conservadora para gerar marcadores únicos por grão.

### 7.3 Borda do container
**Causa:** reflexos na borda do vidro têm H próximo do laranja dos grãos.  
**Solução:** HoughCircles no canal S (onde o vidro se diferencia melhor do conteúdo). Container não está centralizado nas imagens — máscara circular fixa foi descartada.

### 7.4 Reflexos nos grãos
**Causa:** reflexos especulares têm S baixo mas H que pode cair no range laranja.  
**Solução:** S_min=150 no inRange exclui a maioria dos reflexos.

### 7.5 Performance do SLIC
**Causa:** implementação em loops Python puro.  
**Impacto:** ~30–60 segundos por imagem em 320×320. Aceitável para fins acadêmicos; em produção exigiria vetorização com NumPy.

### 7.6 Generalização entre imagens
Imagens com iluminação diferente (imagem 3 do dataset) apresentam pior resultado — os parâmetros do inRange foram calibrados para as imagens 1 e 2. Uma melhoria seria normalizar a iluminação (equalização do V) antes do inRange.

---

## 8. Conformidade com o Enunciado

| Requisito | Status | Observação |
|---|---|---|
| Filtragem no domínio da frequência | ✅ | Passa-Baixa Gaussiano no canal V |
| Morfologia matemática | ✅ | Abertura + Erosão from scratch |
| Segmentação com superpixels (SLIC) | ✅ | SLIC from scratch + classificação |
| Watershed com marcadores superpixel | ✅ | Separação de grãos tocando |
| Avaliação IoU e Dice | ✅ | `pipeline_v2.ipynb` célula 6 |
| Contagem de segmentos | ✅ | `pipeline_v2.ipynb` célula 6 |
| From scratch (morfologia e segmentação) | ✅ | Sem uso de cv2.morphology ou skimage.slic |
| Sem Deep Learning | ✅ | Apenas técnicas clássicas |

---

## 9. Estrutura do Código

```
pdi_m2/
├── pipeline_v2.ipynb    # pipeline principal — versão simplificada (executar em ordem)
├── pipeline.ipynb       # versão anterior (referência)
├── functions.py         # todas as funções auxiliares
│   ├── normalizar_raw_image()
│   ├── detectar_mascara_container()
│   ├── apply_filtro_frequencia()
│   ├── criar_kernel(), erosao(), dilatacao()
│   ├── abertura(), fechamento()
│   ├── slic(), classificar_superpixels()
│   └── gabarito()
├── main.py              # imports e configuração
└── data/                # dataset (seeds 1–5, teste 1–3)
```
