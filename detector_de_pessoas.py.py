import cv2
import sys
import time

# ===============================
# CONFIGURAÇÕES — caminhos fixos
# ===============================
CAMINHO_IMAGEM = r"C:\Program Files (x86)\este\pedestres.jpeg"
CAMINHO_VIDEO = r"C:\Program Files (x86)\video\pedestres.mp4"

# Variável global para controle de encerramento
encerrar_programa = False

# ===============================
# Redimensiona mantendo 16:9 (usado só no vídeo)
# ===============================
def redimensionar_para_16_9(img, largura=1280, altura=720):
    return cv2.resize(img, (largura, altura))

# ===============================
# Função de detecção de pedestres (com filtro de confiança)
# ===============================
def detectar_pedestres(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    # 🔹 Parâmetros ajustados + pesos retornados
    boxes, weights = hog.detectMultiScale(
        gray,
        winStride=(4, 4),
        padding=(8, 8),
        scale=1.08
    )

    ajustadas = []
    for (x, y, w, h), weight in zip(boxes, weights):
        # 🔹 Filtra detecções com baixa confiança
        if weight > 0.6:
            y = max(0, y - 10)
            h = int(h * 1.1)
            ajustadas.append((x, y, w, h))

    return ajustadas

# ===============================
# Detecção em imagem
# ===============================
def detectar_em_imagem():
    global encerrar_programa
    if encerrar_programa:
        return

    img = cv2.imread(CAMINHO_IMAGEM)
    if img is None:
        print(f"❌ Erro ao carregar imagem: {CAMINHO_IMAGEM}")
        return

    # 🔹 Redimensiona a imagem especificamente para 474x297
    img = cv2.resize(img, (474, 297))

    boxes = detectar_pedestres(img)

    for (x, y, w, h) in boxes:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    texto = f"Pedestres detectados: {len(boxes)}"
    (w_text, _), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x_text = (img.shape[1] - w_text) // 2
    cv2.putText(img, texto, (x_text, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2)
    
    # 🔹 Texto "Pressione ESC para sair" ainda menor (0.4)
    cv2.putText(img, "Pressione ESC para sair", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    cv2.imshow('Detectador de Pedestres - Imagem', img)
    print(f"✅ {len(boxes)} pedestres detectados na imagem (filtrados por confiança).")

    while True:
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == 27:
            break

    cv2.destroyAllWindows()

# ===============================
# Detecção em vídeo
# ===============================
def detectar_em_video(fonte=CAMINHO_VIDEO):
    global encerrar_programa
    if encerrar_programa:
        return

    cap = cv2.VideoCapture(fonte)
    if not cap.isOpened():
        print(f"❌ Erro ao abrir vídeo: {fonte}")
        return

    print("🎥 Pressione 'q' ou 'ESC' para sair da detecção de vídeo.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("🏁 Fim do vídeo ou erro na captura.")
            break

        frame = redimensionar_para_16_9(frame)
        boxes = detectar_pedestres(frame)

        for (x, y, w, h) in boxes:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.putText(frame, f"Pedestres: {len(boxes)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, "Pressione Q ou ESC para sair", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow('Detecção de Pedestres - Vídeo', frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla in [ord('q'), 27]:
            break
        if encerrar_programa:
            break

    cap.release()
    cv2.destroyAllWindows()

# ===============================
# Menu principal
# ===============================
def menu_principal():
    global encerrar_programa

    while True:
        print("\n=== DETECTOR DE PEDESTRES ===")
        print("1️⃣  Ver imagem")
        print("2️⃣  Ver vídeo (arquivo)")
        print("0️⃣  Sair")

        opcao = input("Escolha uma opção: ").strip()

        if opcao == "1":
            detectar_em_imagem()
        elif opcao == "2":
            detectar_em_video(CAMINHO_VIDEO)
        elif opcao == "0":
            print("👋 Encerrando programa...")
            encerrar_programa = True
            cv2.destroyAllWindows()
            time.sleep(1)
            sys.exit(0)
        else:
            print("❌ Opção inválida. Tente novamente.")

# ===============================
# Execução do programa
# ===============================
if __name__ == "__main__":
    menu_principal()
