from main import *
### Pré processamento
def gabarito(img_path, gab_path):

    image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    
    tree = ET.parse(gab_path)
    for elem in tree.iter():
        if 'object' in elem.tag or 'part' in elem.tag:
            for attr in list(elem):
                if 'bndbox' in attr.tag:
                    for dim in list(attr):
                        if 'xmin' in dim.tag:
                            xmin = int(round(float(dim.text)))
                        if 'ymin' in dim.tag:
                            ymin = int(round(float(dim.text)))
                        if 'xmax' in dim.tag:
                            xmax = int(round(float(dim.text)))
                        if 'ymax' in dim.tag:
                            ymax = int(round(float(dim.text)))
                
                    
                    cv2.rectangle(image, (xmin, ymin),
                                (xmax, ymax), (0, 255, 0), 2)
    
    return image

def normalizar_raw_image(img_raw):
    x0, x1 = 500, 1600
    y0, y1 = 50, 1080
    
    croped = img_raw[y0:y1, x0:x1]

    resized = cv2.resize(croped, (320, 320), interpolation=cv2.INTER_AREA)
    

    img_hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    #mascara grao - Laranja - Range dos canais HSV
    # mask_min_grao = np.array([5,  80,  80])   # H, S, V min
    # mask_max_grao= np.array([25, 255, 255])  # H, S, V max
    # mask = cv2.inRange(img_hsv, mask_min_grao, mask_max_grao)

    

    return img_hsv, resized


    rows, cols = shape[:2]
    r, c = np.mgrid[0:rows:1, 0:cols:1]
    c -= center[0]
    r -= center[1]
    d = np.power(c, 2.0) + np.power(r, 2.0)
    lpFilter_matrix = np.zeros(shape, np.float32)
    if lpType == 0:  # ideal low-pass filter
        lpFilter = np.copy(d)
        lpFilter[lpFilter < pow(radius, 2.0)] = 1
        lpFilter[lpFilter >= pow(radius, 2.0)] = 0
    elif lpType == 1: #Butterworth low-pass filter 
        lpFilter = 1.0 / (1 + np.power(np.sqrt(d)/radius, 2*n))
    elif lpType == 2: # Gaussian low pass filter
        lpFilter = np.exp(-d/(2*pow(radius, 2.0)))
    lpFilter_matrix[:, :, 0] = lpFilter
    lpFilter_matrix[:, :, 1] = lpFilter
    return lpFilter_matrix


def detectar_mascara_container(img_bgr):
    # Canal S do HSV destaca a borda do vidro melhor que o grayscale:
    # vidro (baixa saturação) contrasta com fundo verde e grãos laranja (alta saturação)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    _, s, _ = cv2.split(img_hsv)

    # blur para reduzir ruído antes do Hough
    s_blur = cv2.GaussianBlur(s, (9, 9), 2)

    circles = cv2.HoughCircles(
        s_blur,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=200,     # só existe um container por imagem
        param1=50,
        param2=25,       # menor que antes — borda do vidro tem contraste moderado no canal S
        minRadius=100,
        maxRadius=170    # ajusta se o container for maior/menor
    )

    mascara = np.zeros(s.shape, dtype=np.uint8)

    if circles is not None:
        cx, cy, r = np.round(circles[0][0]).astype(int)
        # +15 para não cortar grãos próximos à borda
        cv2.circle(mascara, (cx, cy), r + 15, 255, -1)
    else:
        # fallback: se Hough falhar, retorna máscara cheia (sem corte)
        mascara[:] = 255

    return mascara

## FILTRAGEM DE FREQUENCIA

## PASSA ALTA
def createPA(shape, center, radius, lpType, n):
    rows, cols = shape[:2]
    r, c = np.mgrid[0:rows:1, 0:cols:1]
    c -= center[0]
    r -= center[1]
    d = np.power(c, 2.0) + np.power(r, 2.0)
    lpFilter_matrix = np.zeros(shape, np.float32)
    lpFilter = ""
    if lpType == "Ideal":  # Ideal high pass filter
        lpFilter = np.copy(d)
        lpFilter[lpFilter < pow(radius, 2.0)] = 0
        lpFilter[lpFilter >= pow(radius, 2.0)] = 1
    elif lpType == "Butterworth": #Butterworth Highpass Filters 
        lpFilter = 1.0 - 1.0 / (1 + np.power(np.sqrt(d)/radius, 2*n))
    elif lpType == "Gaussian": # Gaussian Highpass Filter 
        lpFilter = 1.0 - np.exp(-d/(2*pow(radius, 2.0)))
    else:
        raise ValueError(
            f"lpType inválido: {lpType!r}. "
            "Use: 'Ideal', 'Butterworth' ou 'Gaussian'."
        )
    


    lpFilter_matrix[:, :, 0] = lpFilter
    lpFilter_matrix[:, :, 1] = lpFilter

    return lpFilter_matrix

## PASSA BAIXA  
def createPB(shape, center, radius, lpType, n):
    rows, cols = shape[:2]
    r, c = np.mgrid[0:rows:1, 0:cols:1]
    c -= center[0]
    r -= center[1]
    d = np.power(c, 2.0) + np.power(r, 2.0)
    lpFilter_matrix = np.zeros(shape, np.float32)
    lpFilter = ""
    if lpType == "Ideal":  # ideal low-pass filter
        lpFilter = np.copy(d)
        lpFilter[lpFilter < pow(radius, 2.0)] = 1
        lpFilter[lpFilter >= pow(radius, 2.0)] = 0
    elif lpType == "Butterworth": #Butterworth low-pass filter 
        lpFilter = 1.0 / (1 + np.power(np.sqrt(d)/radius, 2*n))
    elif lpType == "Gaussian": # Gaussian low pass filter
        lpFilter = np.exp(-d/(2*pow(radius, 2.0)))
    lpFilter_matrix[:, :, 0] = lpFilter
    lpFilter_matrix[:, :, 1] = lpFilter

    return lpFilter_matrix

## PASSA FAIXA
def createPF(shape, center, lpType, n,bandCenter, bandWidth ):
    rows, cols = shape[:2]
    r, c = np.mgrid[0:rows:1, 0:cols:1]
    c -= center[0]
    r -= center[1]
    d = np.sqrt(np.power(c, 2.0) + np.power(r, 2.0))
    lpFilter_matrix = np.zeros(shape, np.float32)
    if lpType == "Ideal":  # Ideal bandpass filter
        lpFilter = np.copy(d)
        lpFilter[:, :] = 1
        lpFilter[d > (bandCenter+bandWidth/2)] = 0
        lpFilter[d < (bandCenter-bandWidth/2)] = 0
    elif lpType == "Butterworth": #Butterworth bandpass filter
        lpFilter = 1.0 - 1.0 / (1 + np.power(d*bandWidth/(d - pow(bandCenter,2)), 2*n))
    elif lpType == "Gaussian": # Gaussian bandpass filter
        lpFilter = np.exp(-pow((d-pow(bandCenter,2))/(d*bandWidth), 2))
    lpFilter_matrix[:, :, 0] = lpFilter
    lpFilter_matrix[:, :, 1] = lpFilter
    return lpFilter_matrix
## REJEITA FAIXA
def createRF(shape, center, lpType, n,bandCenter, bandWidth ):
    
    rows, cols = shape[:2]
    r, c = np.mgrid[0:rows:1, 0:cols:1]
    c -= center[0]
    r -= center[1]
    d = np.sqrt(np.power(c, 2.0) + np.power(r, 2.0))
    lpFilter_matrix = np.zeros(shape, np.float32)
    if lpType == "Ideal":  # Ideal band stop filter
        lpFilter = np.copy(d)
        lpFilter[:, :] = 0
        lpFilter[d > (bandCenter+bandWidth/2)] = 1
        lpFilter[d < (bandCenter-bandWidth/2)] = 1
    elif lpType == "Butterworth": #Butterworth band stop filter
        lpFilter = 1.0 / (1 + np.power(d*bandWidth/(d - pow(bandCenter,2)), 2*n))
    elif lpType == "Gaussian": # Gaussian band stop filter
        lpFilter = 1 - np.exp(-pow((d-pow(bandCenter,2))/(d*bandWidth), 2))
    lpFilter_matrix[:, :, 0] = lpFilter
    lpFilter_matrix[:, :, 1] = lpFilter
    return lpFilter_matrix

def apply_filtro_frequencia(img, j_param):
    
    dft = cv2.dft(img, flags = cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)

    ### 
    
    nrows, ncols = dft_shift.shape[:2] 
    real = np.power(dft_shift[:, :, 0], 2.0)
    imaginary = np.power(dft_shift[:, :, 1], 2.0)
    amplitude = np.sqrt(real+imaginary)
    minValue, maxValue, minLoc, maxLoc = cv2.minMaxLoc(amplitude)
    shap = dft_shift.shape
    center = (ncols // 2, nrows // 2)


    if j_param['filtro'] == "Passa Alta":
        mask = createPA(shap, 
                        center, 
                        j_param['radius'],
                        j_param['tipo'], 
                        j_param['n_param']
                    )
    elif j_param['filtro'] == "Passa Baixa":
        mask = createPB(shap, 
                        center, 
                        j_param['radius'],
                        j_param['tipo'], 
                        j_param['n_param']
                    )
    elif j_param['filtro'] == "Passa Faixa":
        mask = createPF(shap, 
                        center, 
                        j_param['tipo'],
                        j_param['n_param'], 
                        j_param['bandCenter'], 
                        j_param['bandWidth']
                    )
    elif j_param['filtro'] == "Rejeita Faixa":
        mask = createRF(shap, 
                        center, 
                        j_param['tipo'],
                        j_param['n_param'], 
                        j_param['bandCenter'], 
                        j_param['bandWidth']
                    )
    # mask2 = np.dstack([mask, mask])
    
    filtered_freq = dft_shift*mask
    f_ishift = np.fft.ifftshift(filtered_freq)  #inversa da fft
    img_back = cv2.idft(f_ishift)        #inversa da dft
    img_back = cv2.magnitude(img_back[:,:,0],img_back[:,:,1])  #recuperando a imagem capturando a magnitude (intesidade) 


    img_back = np.array(img_back, dtype=np.float32)
    filtered_img = np.abs(img_back)
    filtered_img -= filtered_img.min()
    filtered_img = filtered_img*255 / filtered_img.max()
    final_img = filtered_img.astype(np.uint8)

    return final_img



### MORFOLOGIA

#Kernel
def criar_kernel(formato, tamanho):

    """
    Cria elementos estruturantes para operações morfológicas.
    Formatos:
    - "quadrado"
    - "cruz"
    - "circulo"
    - "retangulo
    """
    if isinstance(tamanho, int):
        altura = largura = tamanho
    else:
        altura, largura = tamanho

    if altura % 2 == 0 or largura % 2 == 0:
        raise ValueError("Valor invalido pro kernel, use valores ímpars")

    if formato == "quadrado":
        kernel = np.ones((altura, largura), dtype=np.uint8)

    elif formato == "cruz":
        kernel = np.zeros((altura, largura), dtype=np.uint8)

        centro_y = altura // 2
        centro_x = largura // 2

        kernel[centro_y, :] = 1
        kernel[:, centro_x] = 1

    elif formato == "circulo":
        kernel = np.zeros((altura, largura), dtype=np.uint8)

        centro = tamanho // 2
        raio = centro

        for y in range(altura):
            for x in range(largura):
                distancia = np.sqrt((y - centro) ** 2 + (x - centro) ** 2)

                if distancia <= raio:
                    kernel[y, x] = 1

    elif formato == "retangulo":
        kernel = np.ones((altura, largura), dtype=np.uint8)

    return kernel


#Erosão
def erosao(img, kernel, objeto="preto"):
    
    """
    Aplica erosão em uma imagem limiarizada.

    objeto:
    - "branco": considera pixels brancos
    - "preto": considera pixels pretos
    """

    img = (img > 0).astype(np.uint8)
    k = (kernel > 0).astype(np.uint8)

    altura, largura = img.shape
    kh, kw = k.shape

    pad_y = kh // 2
    pad_x = kw // 2

    if objeto == "branco":
        valor_objeto = 1
        valor_fundo = 0

    elif objeto == "preto":
        valor_objeto = 0
        valor_fundo = 1

    #padding com valor de fundo
    img_padded = np.pad(
        img,
        ((pad_y, pad_y), (pad_x, pad_x)),
        mode="constant",
        constant_values=valor_fundo
    )

    #Resultado começa preenchido com fundo
    resultado = np.full_like(img, valor_fundo, dtype=np.uint8)

    #percorre a imagem
    for y in range(altura):
        for x in range(largura):

            img_igual_kernel = True

            #percorre o kernel
            for i_kernel in range(kh):
                for j_kernel in range(kw):

                    if k[i_kernel, j_kernel] == 1:

                        pixel = img_padded[y + i_kernel, x + j_kernel]

                        #confere se o pixel não bate com o kernel
                        if pixel != valor_objeto:
                            img_igual_kernel = False

            if img_igual_kernel == True:
                resultado[y, x] = valor_objeto
            else:
                resultado[y, x] = valor_fundo

    resultado = resultado * 255
    resultado = resultado.astype(np.uint8)

    return resultado


#Dilatação
def dilatacao(img, kernel, objeto="preto"):
    """
    Aplica dilatação em uma imagem limiarizada.

    objeto:
    - "branco": considera pixels brancos
    - "preto": considera pixels pretos
    """

    img = (img > 0).astype(np.uint8)
    k = (kernel > 0).astype(np.uint8)

    altura, largura = img.shape
    kh, kw = k.shape

    pad_y = kh // 2
    pad_x = kw // 2

    if objeto == "branco":
        valor_objeto = 1
        valor_fundo = 0

    elif objeto == "preto":
        valor_objeto = 0
        valor_fundo = 1

    #padding com valor de fundo
    img_padded = np.pad(
        img,
        ((pad_y, pad_y), (pad_x, pad_x)),
        mode="constant",
        constant_values=valor_fundo
    )

    #Resultado começa preenchido com fundo
    resultado = np.full_like(img, valor_fundo, dtype=np.uint8)

    #percorre a imagem
    for y in range(altura):
        for x in range(largura):

            encontrou_objeto = False

            #percorre o kernel
            for i_kernel in range(kh):
                for j_kernel in range(kw):

                    if k[i_kernel, j_kernel] == 1:

                        pixel = img_padded[y + i_kernel, x + j_kernel]

                        #confere se o pixel não bate com o kernel
                        if pixel == valor_objeto:
                            encontrou_objeto = True

            if encontrou_objeto == True:
                resultado[y, x] = valor_objeto
            else:
                resultado[y, x] = valor_fundo

    resultado = resultado * 255
    resultado = resultado.astype(np.uint8)

    return resultado



def apply_limiar(img_in, limiar):
    
    img_in = img_in.copy()
    img_out = np.zeros(img_in.shape)

    for i in range(img_in.shape[0]):
        for j in range(img_in.shape[1]):
            if img_in[i, j] > limiar:
                img_out[i, j] = 255
            else:
                img_out[i, j] = 0

    
    img_out = img_out.astype(np.uint8)

    return img_out



def abertura(img, kernel, objeto="branco"):
    """
    Aplica abertura em uma imagem limiarizada.

    Abertura = erosão + dilatação.
    """
    img_erodida = erosao(img, kernel, objeto)
    img_aberta = dilatacao(img_erodida, kernel, objeto)

    return img_aberta


def fechamento(img, kernel, objeto="branco"):
    """
    Aplica fechamento em uma imagem limiarizada.

    Fechamento = dilatação + erosão.
    """
    img_dilatada = dilatacao(img, kernel, objeto)
    img_fechada = erosao(img_dilatada, kernel, objeto)

    return img_fechada


### SLIC (Simple Linear Iterative Clustering) — implementado from scratch

def _slic_initialize_clusters(image, S):
    h, w = image.shape[:2]
    clusters = []
    for y in range(S // 2, h, S):
        for x in range(S // 2, w, S):
            color = image[y, x].astype(float) if hasattr(image[y, x], 'astype') else float(image[y, x])
            clusters.append([float(y), float(x), color])
    return clusters


def _slic_distance(y, x, cluster, image, S, m):
    yc, xc, ic = cluster
    ds2 = (y - yc)**2 + (x - xc)**2
    pixel = image[y, x]
    if image.ndim == 2:
        dc2 = (float(pixel) - float(ic))**2
    else:
        dc2 = np.sum((pixel.astype(float) - np.asarray(ic, dtype=float))**2)
    # m controla o balanço entre distância de cor e distância espacial
    return np.sqrt(dc2 + (m / S)**2 * ds2)


def slic(image, num_superpixels, m=10, max_iter=10):
    """
    Segmenta a imagem em superpixels compactos e homogêneos.

    image:           imagem de entrada (grayscale ou colorida)
    num_superpixels: número aproximado de superpixels desejados
    m:               compacidade — maior m = superpixels mais quadrados
    max_iter:        número de iterações de refinamento
    retorna:         mapa de labels (h x w), cada valor = id do superpixel
    """
    h, w = image.shape[:2]
    S = max(1, int(np.sqrt((h * w) / num_superpixels)))
    clusters = _slic_initialize_clusters(image, S)
    K = len(clusters)

    labels = -np.ones((h, w), dtype=np.int32)
    distances = np.full((h, w), np.inf)

    for _ in range(max_iter):
        for k, cluster in enumerate(clusters):
            yc, xc, _ = cluster
            y0 = int(max(yc - S, 0));  y1 = int(min(yc + S, h))
            x0 = int(max(xc - S, 0));  x1 = int(min(xc + S, w))
            for y in range(y0, y1):
                for x in range(x0, x1):
                    d = _slic_distance(y, x, cluster, image, S, m)
                    if d < distances[y, x]:
                        distances[y, x] = d
                        labels[y, x] = k

        new_clusters = []
        for k in range(K):
            ys, xs = np.where(labels == k)
            if len(ys) == 0:
                new_clusters.append(clusters[k])
                continue
            yc, xc = np.mean(ys), np.mean(xs)
            ic = np.mean(image[ys, xs]) if image.ndim == 2 else np.mean(image[ys, xs], axis=0)
            new_clusters.append([yc, xc, ic])

        clusters = new_clusters
        distances.fill(np.inf)

    return labels


def classificar_superpixels(labels, mask, threshold=0.5):
    """
    Classifica cada superpixel como grão ou fundo pela sobreposição com a máscara morfológica.

    labels:    mapa de labels do SLIC
    mask:      máscara binária da morfologia (255 = grão)
    threshold: fração mínima de pixels na máscara para considerar o superpixel como grão
    retorna:   máscara binária refinada pelos contornos dos superpixels
    """
    K = labels.max() + 1
    slic_mask = np.zeros_like(mask)
    for k in range(K):
        pixels_k = labels == k
        total = np.sum(pixels_k)
        overlap = np.sum((mask > 0) & pixels_k)
        if total > 0 and (overlap / total) > threshold:
            slic_mask[pixels_k] = 255
    return slic_mask