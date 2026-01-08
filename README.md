# Video Analysis Application

## FIAP Tech Challenge - Fase 4 - IA para Devs

Aplicação de análise de vídeo que incorpora técnicas de reconhecimento facial, análise de expressões emocionais, detecção de atividades e identificação de anomalias.

## Funcionalidades

1. **Reconhecimento Facial**: Identifica e marca os rostos presentes no vídeo usando MediaPipe
2. **Análise de Expressões Emocionais**: Analisa as expressões emocionais dos rostos identificados usando DeepFace
3. **Detecção de Atividades**: Detecta e categoriza as atividades sendo realizadas no vídeo usando YOLOv8
4. **Detecção de Anomalias**: Identifica movimentos anômalos (gestos bruscos, comportamentos atípicos)
5. **Geração de Resumo**: Cria um relatório automático com as principais atividades e emoções detectadas

## Requisitos

- Python 3.9+
- OpenCV
- MediaPipe
- DeepFace
- Ultralytics (YOLOv8)
- Outras dependências listadas em `requirements.txt`

## Instalação

### 1. Clone o repositório

```bash
git clone https://github.com/jadson-medeiros/fiap-4.git
cd fiap-4
```

### 2. Crie um ambiente virtual (recomendado)

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows
```

### 3. Instale as dependências

```bash
pip install -r requirements.txt
```

**Nota para macOS com Apple Silicon (M1/M2/M3):**
```bash
pip install tensorflow-macos tensorflow-metal
```

## Uso

### Execução básica

```bash
python main.py caminho/para/video.mp4
```

### Opções disponíveis

```bash
python main.py video.mp4 [opções]

Opções:
  --output-dir, -o DIR    Diretório para salvar resultados (padrão: output)
  --frame-skip, -f N      Processar a cada N frames (padrão: 1 = todos)
  --no-output-video       Não gerar vídeo de saída anotado
  --preview, -p           Mostrar prévia em tempo real
```

### Exemplos

```bash
# Análise básica
python main.py video.mp4

# Salvar resultados em diretório específico
python main.py video.mp4 --output-dir resultados

# Processar a cada 2 frames (mais rápido)
python main.py video.mp4 --frame-skip 2

# Ver prévia em tempo real (pressione 'q' para parar)
python main.py video.mp4 --preview

# Gerar apenas relatório, sem vídeo de saída
python main.py video.mp4 --no-output-video
```

## Estrutura do Projeto

```
fiap-4/
├── main.py                     # Script principal
├── requirements.txt            # Dependências do projeto
├── README.md                   # Este arquivo
├── src/
│   ├── __init__.py
│   ├── face_detection.py       # Módulo de reconhecimento facial
│   ├── emotion_analysis.py     # Módulo de análise de emoções
│   ├── activity_detection.py   # Módulo de detecção de atividades
│   ├── anomaly_detection.py    # Módulo de detecção de anomalias
│   └── report_generator.py     # Módulo de geração de relatórios
├── output/                     # Diretório de saída (criado automaticamente)
│   ├── video_analyzed.mp4      # Vídeo com anotações
│   ├── analysis_report_*.txt   # Relatório em texto
│   └── analysis_report_*.json  # Relatório em JSON
└── models/                     # Modelos (baixados automaticamente)
```

## Saídas

### Vídeo Anotado
- Vídeo com marcações visuais de rostos, emoções, atividades e anomalias
- Formato: MP4

### Relatório de Texto
Contém:
- Informações do vídeo (resolução, FPS, duração, total de frames)
- Estatísticas de reconhecimento facial
- Distribuição de emoções detectadas
- Atividades identificadas
- Anomalias detectadas
- Resumo com total de frames analisados e número de anomalias

### Relatório JSON
Dados estruturados para processamento posterior com todas as métricas coletadas.

## Emoções Detectadas

| Inglês | Português |
|--------|-----------|
| angry | Raiva |
| disgust | Nojo |
| fear | Medo |
| happy | Feliz |
| sad | Triste |
| surprise | Surpresa |
| neutral | Neutro |

## Atividades Detectadas

| Inglês | Português |
|--------|-----------|
| walking | Caminhando |
| standing | Em pé |
| sitting | Sentado |
| running | Correndo |
| talking | Conversando |
| using_phone | Usando celular |
| working | Trabalhando |
| gesturing | Gesticulando |

## Tipos de Anomalias

| Tipo | Descrição |
|------|-----------|
| Movimento Brusco | Movimento súbito detectado pelo fluxo óptico |
| Velocidade Incomum | Pessoa se movendo muito mais rápido que o normal |
| Mudança de Direção | Mudança abrupta na direção do movimento |
| Postura Incomum | Posição corporal atípica (ex: possível queda) |

## Tecnologias Utilizadas

- **OpenCV**: Processamento de vídeo e imagem
- **MediaPipe**: Detecção facial em tempo real
- **DeepFace**: Análise de expressões emocionais
- **YOLOv8**: Detecção de objetos e estimativa de pose
- **NumPy/SciPy**: Processamento numérico e estatístico

## Dicas de Performance

1. Use `--frame-skip 2` ou maior para vídeos longos
2. Vídeos com resolução menor processam mais rápido
3. GPU acelera significativamente o processamento (CUDA/MPS)

## Troubleshooting

### Erro de importação do TensorFlow
```bash
pip install --upgrade tensorflow
```

### Erro com dlib no macOS
```bash
brew install cmake
pip install dlib
```

### Modelos YOLO não baixam
Os modelos são baixados automaticamente na primeira execução. Certifique-se de ter conexão com a internet.

## Autor

Desenvolvido para o Tech Challenge da Pós-Tech FIAP - IA para Devs - Fase 4
