# Face Finder API 🧑‍💻🔍

Uma API de detecção e reconhecimento facial moderna e de alto desempenho, construída com **Python, FastAPI e OpenCV**.

Este projeto é uma evolução de um sistema legado escrito em **C/C++ (SDL2 + Facefinder)**. Ele foi reescrito para arquitetura web (REST API), mantendo **100% de compatibilidade** com o banco de dados SQLite original (que armazena as faces como matrizes binárias brutas - Raw BLOBs - de 64x64 pixels).

---

## 🚀 Funcionalidades

- **Detecção Facial:** Utiliza o algoritmo *Haar Cascade* para identificar rostos em imagens ou streams de vídeo.
- **Reconhecimento de Alta Precisão:** Implementa *Template Matching Normalizado* (`TM_CCOEFF_NORMED`) combinado com equalização de histograma para comparar estruturalmente as faces.
- **Compatibilidade C/C++:** Lê e grava nativamente matrizes binárias puras em formato `64x64` (Raw BLOBs) no SQLite.
- **Cliente Web Integrado:** Acompanha um frontend em HTML/JS (`index.html`) para capturar imagens da webcam do usuário e interagir com a API.
- **Stream de Vídeo:** Transmissão de vídeo em tempo real (`/video-feed`) com caixas delimitadoras (bounding boxes) desenhadas sobre os rostos.
- **Raio-X do Banco (Galeria):** Ferramenta visual para inspecionar as matrizes de 64x64 armazenadas no banco de dados.

---

## 🛠️ Tecnologias Utilizadas

- **Python 3.13**
- **FastAPI**: Framework web assíncrono e ultra-rápido.
- **OpenCV (cv2)**: Biblioteca open-source líder em Visão Computacional.
- **SQLite3**: Banco de dados relacional leve (embutido).
- **Uvicorn**: Servidor web ASGI.

---

## 📦 Instalação e Configuração

1. **Clone o repositório ou acesse a pasta do projeto:**
```bash
cd face_finder_Python
```

2. **Crie um ambiente virtual (Recomendado):**
```bash
# No Windows:
python -m venv venv
venv\Scripts\activate

# No Linux/Mac:
python3 -m venv venv
source venv/bin/activate
```

3. **Instale as dependências:**
```bash
pip install -r requirements.txt
```

---

## ⚙️ Como Executar

Inicie o servidor local FastAPI com o Uvicorn:

```bash
uvicorn main:app --reload
```

A API estará rodando em `http://localhost:8000`.

### Interfaces Disponíveis:
- **Documentação Interativa (Swagger):** http://localhost:8000/docs
- **Cliente Web de Captura:** Basta abrir o arquivo `index.html` no seu navegador favorito.
- **Stream da Câmera ao Vivo:** http://localhost:8000/camera
- **Galeria do Banco de Dados:** http://localhost:8000/view-db

---

## 📡 Endpoints da API

### `POST /detect-faces/`
Recebe o upload de uma imagem via `multipart/form-data`, detecta todos os rostos presentes e os compara com o banco de dados. Retorna as coordenadas das bounding boxes e o nome do usuário reconhecido (com pontuação de similaridade).

### `POST /register-face/`
Recebe o nome do usuário e uma imagem. Detecta automaticamente o rosto, recorta, converte para tons de cinza, redimensiona para o padrão `64x64` e salva no SQLite no formato Raw BLOB (Compatível com o app C/C++).

### `GET /video-feed`
Inicia a webcam do servidor e retorna uma resposta multipart (stream) no formato de vídeo (JPEG frames). Desenha o reconhecimento ao vivo sobre os rostos.

### `GET /camera`
Retorna uma interface HTML simples que consome o endpoint `/video-feed`.

### `GET /view-db`
Varre o SQLite, decodifica as matrizes brutas do formato C/C++ para imagens JPEG codificadas em Base64 e as exibe em uma galeria visual no navegador.

---

## 📝 Notas de Desenvolvimento
* O threshold (limite de similaridade) padrão configurado para dar "Match" em um rosto é de **0.70 (70%)**.
* As imagens processadas são decodificadas diretamente na memória (`np.frombuffer` / `cv2.imdecode`) para garantir máxima performance sem tocar no disco.