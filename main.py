import cv2
import numpy as np
import sqlite3
import base64
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse, StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Face Finder API",
    description="API de detecção facial moderna baseada em OpenCV",
    version="1.0.0"
)

# Configuração de CORS para permitir requisições do front-end HTML local
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Em produção, limite isso para o domínio real do seu front
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Carrega o classificador pré-treinado do OpenCV
cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(cascade_path)

DB_PATH = "faces.db"

def calcular_semelhanca(img1, img2):
    """Calcula a semelhança estrutural usando Template Matching Normalizado (alta precisão)."""
    print(f"[DEBUG] calcular_semelhanca - Shape rosto detectado: {img1.shape} | Shape banco: {img2.shape}")
    
    # Converte ambas as imagens para tons de cinza
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if len(img1.shape) == 3 else img1
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) if len(img2.shape) == 3 else img2
    
    # O segredo do C++: Redimensionar o rosto DETECTADO para o padrão do banco (ex: 64x64)
    # Em vez de ampliar o banco, o que causa perda de qualidade e borrões.
    gray1_resized = cv2.resize(gray1, (gray2.shape[1], gray2.shape[0]))
    
    # Equalização de Histograma para normalizar a iluminação e contraste em ambas as fotos
    gray1_eq = cv2.equalizeHist(gray1_resized)
    gray2_eq = cv2.equalizeHist(gray2)
    
    # Compara as características estruturais dos pixels equalizados. 
    # TM_CCOEFF_NORMED retorna um valor de -1.0 a 1.0 (onde 1.0 = 100% de match)
    res = cv2.matchTemplate(gray1_eq, gray2_eq, cv2.TM_CCOEFF_NORMED)
    score = float(res[0][0])
    print(f"[DEBUG] calcular_semelhanca - Score obtido: {score:.4f}")
    return score

def decodificar_imagem_banco(db_blob, db_id):
    """Tenta decodificar a imagem comprimida, com fallback para matriz bruta do C/C++."""
    db_nparr = np.frombuffer(db_blob, np.uint8)
    db_img = cv2.imdecode(db_nparr, cv2.IMREAD_COLOR)
    
    if db_img is not None:
        return db_img
        
    # Fallback: O app em C pode ter salvo os pixels puros da Matriz (sem compressão)
    tamanho = len(db_blob)
    if tamanho > 0:
        # Tenta adivinhar se é uma matriz quadrada (muito comum em crop de rostos, ex: 150x150)
        lado_gray = int(np.sqrt(tamanho))
        lado_color = int(np.sqrt(tamanho // 3)) if tamanho % 3 == 0 else 0
        
        if lado_gray * lado_gray == tamanho:
            print(f"[DEBUG] Aviso: BLOB ID {db_id} lido como Matriz Raw Escala de Cinza {lado_gray}x{lado_gray}")
            return db_nparr.reshape((lado_gray, lado_gray))
        elif lado_color * lado_color * 3 == tamanho:
            print(f"[DEBUG] Aviso: BLOB ID {db_id} lido como Matriz Raw BGR {lado_color}x{lado_color}")
            return db_nparr.reshape((lado_color, lado_color, 3))
            
    print(f"[DEBUG] ERRO CRÍTICO: Não foi possível ler o BLOB ID {db_id} | Tamanho: {tamanho} bytes | Cabeçalho Hex: {db_blob[:8].hex()}")
    return None

def extrair_rosto_se_necessario(img):
    """Verifica se a imagem é grande (foto inteira). Se for, detecta e recorta apenas o rosto."""
    # Se a imagem for pequena (ex: 64x64 ou 200x200), já é um rosto recortado
    if img.shape[0] <= 250 and img.shape[1] <= 250:
        return img
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    if len(faces) > 0:
        x, y, w, h = faces[0]
        return img[y:y+h, x:x+w]
        
    return img # Retorna original se não detectar nada

@app.post("/detect-faces/")
async def detect_faces(file: UploadFile = File(...)):
    try:
        # Lê a imagem diretamente em memória (sem salvar no disco)
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return JSONResponse(
                status_code=400, 
                content={"error": "Arquivo inválido. Envie uma imagem suportada."}
            )

        # Processamento de Imagem
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30)
        )

        # Conecta ao banco de dados SQLite
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        # Garante que as tabelas existam (evita erro caso o banco seja novo)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT, 
                user_id INTEGER, 
                data BLOB,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)
        
        cursor.execute("SELECT f.id, f.data, u.name FROM faces f JOIN users u ON f.user_id = u.id")
        db_faces = cursor.fetchall()

        # Mapeia as coordenadas detectadas
        faces_list = []
        for (x, y, w, h) in faces:
            print(f"\n[DEBUG] --- NOVO ROSTO DETECTADO: x={x}, y={y}, w={w}, h={h} ---")
            face_crop = img[y:y+h, x:x+w]
            
            melhor_match_id = None
            melhor_match_name = None
            maior_semelhanca = -1.0
            
            # Compara o rosto atual com todas as faces no banco de dados
            for db_id, db_blob, db_user_name in db_faces:
                db_img = decodificar_imagem_banco(db_blob, db_id)
                
                if db_img is not None:
                    db_face = extrair_rosto_se_necessario(db_img)
                    print(f"[DEBUG] Comparando com banco -> ID: {db_id} | Usuário: {db_user_name}")
                    semelhanca = calcular_semelhanca(face_crop, db_face)
                    if semelhanca > maior_semelhanca:
                        maior_semelhanca = semelhanca
                        melhor_match_id = db_id
                        melhor_match_name = db_user_name
            
            # Retorna 'Desconhecido' por padrão caso não ache no banco
            face_data = {"x": int(x), "y": int(y), "width": int(w), "height": int(h), "name": "Desconhecido"}
            
            # Só aceita o match se a similaridade for maior ou igual a 70% (0.7)
            print(f"[DEBUG] Maior similaridade final: {maior_semelhanca:.4f} (Mínimo exigido: 0.7)")
            if melhor_match_id is not None and maior_semelhanca >= 0.7:
                print(f"[DEBUG] MATCH ACEITO! Usuário reconhecido: {melhor_match_name}")
                face_data["face_id"] = melhor_match_id
                face_data["name"] = melhor_match_name
                face_data["similarity_score"] = round(float(maior_semelhanca) * 100, 0)
            else:
                print(f"[DEBUG] MATCH RECUSADO. Marcando como Desconhecido.")
                
            faces_list.append(face_data)
            
        conn.close()

        return {
            "filename": file.filename,
            "faces_detected": len(faces_list),
            "faces": faces_list
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/register-face/")
async def register_face(name: str = Form(...), file: UploadFile = File(...)):
    """Endpoint para cadastrar uma nova face vinculada a um nome no banco SQLite."""
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return JSONResponse(status_code=400, content={"error": "Imagem inválida."})
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        if len(faces) == 0:
            return JSONResponse(status_code=400, content={"error": "Nenhum rosto detectado na imagem."})
        if len(faces) > 1:
            return JSONResponse(status_code=400, content={"error": "Múltiplos rostos detectados. Envie uma foto contendo apenas você."})
            
        # Extrai o primeiro rosto encontrado
        x, y, w, h = faces[0]
        face_crop = gray[y:y+h, x:x+w]
        
        # Padroniza para a matriz de 64x64 em escala de cinza que o aplicativo em C++ utiliza
        face_resized = cv2.resize(face_crop, (64, 64))
        face_bytes = face_resized.tobytes()
        
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute("CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL)")
        cursor.execute("CREATE TABLE IF NOT EXISTS faces (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, data BLOB, FOREIGN KEY(user_id) REFERENCES users(id))")
        
        # Insere o usuário
        cursor.execute("INSERT INTO users (name) VALUES (?)", (name,))
        user_id = cursor.lastrowid
        
        # Vincula os bytes do rosto em 64x64 ao usuário recém-criado
        cursor.execute("INSERT INTO faces (user_id, data) VALUES (?, ?)", (user_id, face_bytes))
        
        conn.commit()
        conn.close()
        
        return {"message": f"Rosto de '{name}' cadastrado com sucesso!"}
        
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

def generate_frames():
    """Captura a webcam, detecta rostos e transmite os frames como JPEG."""
    camera = cv2.VideoCapture(0)
    
    # Carrega os dados do SQLite UMA única vez ao abrir a câmera para manter o vídeo rápido (FPS alto)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL)
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS faces (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, data BLOB, FOREIGN KEY(user_id) REFERENCES users(id))
    """)
    cursor.execute("SELECT f.id, f.data, u.name FROM faces f JOIN users u ON f.user_id = u.id")
    db_faces = cursor.fetchall()
    conn.close()

    # Pré-processa as imagens do banco para não ter que decodificar em cada frame do vídeo
    known_faces = []
    for db_id, db_blob, db_user_name in db_faces:
        db_img = decodificar_imagem_banco(db_blob, db_id)
        if db_img is not None:
            db_face = extrair_rosto_se_necessario(db_img)
            known_faces.append((db_face, db_user_name))

    try:
        while True:
            success, frame = camera.read()
            if not success:
                break
                
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            
            for (x, y, w, h) in faces:
                face_crop = frame[y:y+h, x:x+w]
                melhor_match_name = "Desconhecido"
                maior_semelhanca = -1.0
                
                for db_img, db_user_name in known_faces:
                    semelhanca = calcular_semelhanca(face_crop, db_img)
                    if semelhanca > maior_semelhanca:
                        maior_semelhanca = semelhanca
                        melhor_match_name = db_user_name
                
                # Se a similaridade for muito baixa, não confia e chama de "Desconhecido"
                if maior_semelhanca >= 0.7:
                    label = f"{melhor_match_name} ({maior_semelhanca:.2f})"
                    color = (0, 255, 0) # Verde
                else:
                    label = "Desconhecido"
                    color = (0, 0, 255) # Vermelho

                # Desenha o retângulo e o nome na imagem da webcam
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # Codifica o frame resultante de volta para JPEG
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            
            # 'yield' envia o frame imediatamente para o navegador
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    finally:
        # Garante que a câmera seja liberada e a luz desligue quando o navegador for fechado
        camera.release()

@app.get("/video-feed")
def video_feed():
    """Endpoint que transmite o vídeo ao vivo."""
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/camera", response_class=HTMLResponse)
def camera_view():
    """Interface HTML para visualizar a webcam no navegador."""
    return f"""
    <html><head><title>Face Finder - Live</title></head>
    <body style="background:#222; color:white; text-align:center;">
        <h2>Detecção em Tempo Real</h2>
        <img src="/video-feed" style="border: 2px solid #555; border-radius: 8px;" width="800">
    </body></html>
    """

@app.get("/view-db", response_class=HTMLResponse)
def view_db():
    """Página HTML para visualizar as imagens exatas que estão salvas no banco de dados."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT f.id, u.name, f.data FROM faces f JOIN users u ON f.user_id = u.id")
        db_faces = cursor.fetchall()
        conn.close()
    except Exception as e:
        return f"Erro ao acessar banco: {e}"

    html_content = """
    <html><head><title>Raio-X do Banco</title></head>
    <body style='background:#222; color:white; font-family:Arial; text-align:center;'>
        <h2>Galeria de Rostos Salvos no SQLite</h2>
        <div style='display:flex; flex-wrap:wrap; justify-content:center;'>
    """

    for db_id, name, blob in db_faces:
        db_img = decodificar_imagem_banco(blob, db_id)
        if db_img is not None:
            db_face = extrair_rosto_se_necessario(db_img)
            ret, buffer = cv2.imencode('.jpg', db_face)
            if ret:
                b64_str = base64.b64encode(buffer).decode('utf-8')
                html_content += f"""
                <div style='margin: 15px; padding: 15px; background: #333; border-radius: 8px; border: 1px solid #555;'>
                    <img src="data:image/jpeg;base64,{b64_str}" width="128" height="128" style="border-radius: 4px; image-rendering: pixelated;"><br><br>
                    <b>{name}</b><br><small>ID no Banco: {db_id}</small>
                </div>
                """
    html_content += "</div></body></html>"
    return HTMLResponse(content=html_content)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
