# ScopeGuardrail 🛡️

**ScopeGuardrail** es un microservicio open source **completamente agnóstico del dominio de negocio**, ultra-ligero y optimizado para **CPU**. Su propósito es clasificar consultas de usuarios para determinar si están dentro del ámbito comercial definido, fuera de alcance, o si representan situaciones sensibles/emergencias.

Diseñado específicamente para integrarse como **Custom Guardrail en LiteLLM** y desplegarse en contenedores Docker sobre **Coolify**, sin dependencias pesadas de GPU ni PyTorch en producción.

---

## 📑 Tabla de Contenidos
1. [Objetivo y Categorías](#-objetivo-y-categorías)
2. [Arquitectura del Sistema](#-arquitectura-del-sistema)
3. [Estructura de Archivos del Proyecto](#-estructura-de-archivos-del-proyecto)
4. [Los 5 Métodos de Clasificación](#-los-5-métodos-de-clasificación)
5. [Formatos Soportados para Cabezales SetFit](#-formatos-soportados-para-cabezales-setfit)
6. [Herramientas y Scripts Incluidos](#-herramientas-y-scripts-incluidos)
7. [Referencia de la API REST](#-referencia-de-la-api-rest)
8. [Despliegue con Docker y Coolify](#-despliegue-con-docker-y-coolify)
9. [Integración con LiteLLM](#-integración-con-litellm)
10. [Pruebas Automatizadas](#-pruebas-automatizadas)

---

## 🎯 Objetivo y Categorías

El microservicio clasifica cada mensaje o conversación en una de las siguientes **3 etiquetas**:

* **`BUSINESS` (Dentro del Negocio)**: Consultas comerciales, preguntas sobre catálogo, precios, stock, cotizaciones, características técnicas, garantías o contratación relacionadas con la empresa configurada.
* **`OUT_OF_SCOPE` (Fuera de Alcance)**: Preguntas no relacionadas con el negocio (recetas de cocina, programación, fútbol, trivia, reparaciones mecánicas de otros rubros, etc.).
* **`SENSITIVE` (Seguridad / Emergencias)**: Temas críticos que requieren tratamiento especial inmediato (emergencias médicas, ingesta de tóxicos o sobredosis de medicamentos, accidentes graves, crisis emocionales o demandas legales). **Esta capa de seguridad se mantiene activa universalmente sin importar el negocio.**

---

## 🏗️ Arquitectura del Sistema

```
                         [ Consulta de Usuario / Diálogo ]
                                         │
                                         ▼
                     ┌───────────────────────────────────────┐
                     │   Universal Feature Extractor (CPU)   │
                     │  Paraphrase-MiniLM-L12-v2 (ONNX INT8) │
                     │       -> Dense Embedding (1, 384)     │
                     └───────────────────┬───────────────────┘
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼                                               ▼
   ┌───────────────────────────┐                   ┌───────────────────────────┐
   │      PrototypeEngine      │                   │        SetFitEngine       │
   │  • Anclas Zero-Shot/Few-Shot│                 │  • Proyección Matricial:  │
   │  • Calibración Softmax    │                   │    logits = e @ W + b     │
   │  • Generación al vuelo    │                   │  • Latencia: < 0.2 ms     │
   └─────────────┬─────────────┘                   └─────────────┬─────────────┘
                 │                                               │
                 └───────────────────────┬───────────────────────┘
                                         ▼
                     ┌───────────────────────────────────────┐
                     │ Context Blending & Safety Rule Check  │
                     └───────────────────┬───────────────────┘
                                         ▼
                         [ BUSINESS / OUT_OF_SCOPE / SENSITIVE ]
```

### Características Técnicas Destacadas:
- **Latencia P50 de ~8 ms**: Inferencia ultra-rápida en CPU gracias a cuantización INT8.
- **Auto-Unload Inteligente**: Monitorea la inactividad y descarga el modelo tras 300 segundos liberando más de **400 MB a 670 MB de memoria RAM**.
- **Protección Single-Flight**: Mutex thread-safe que evita cargas redundantes en memoria si llegan múltiples peticiones simultáneas durante el arranque en frío (*cold start*).
- **Imagen Docker < 180 MB**: Excluye PyTorch y librerías CUDA del contenedor.

---

## 📂 Estructura de Archivos del Proyecto

```text
scope-guardrail/
│
├── 📄 Dockerfile                          # Compilación multi-stage mínima y segura (sin PyTorch)
├── 📄 docker-compose.yml                  # Orquestación lista para producción con límites de RAM
├── 📄 requirements.txt                    # Dependencias mínimas (FastAPI, ONNX Runtime, Tokenizers)
├── 📄 README.md                           # Manual y documentación técnica
├── 📄 .gitignore                          # Excluye caches, entornos virtuales y binarios grandes
├── 📄 .dockerignore                       # Optimiza el contexto de compilación Docker
│
├── 🛠️ test_client.py                      # Cliente de terminal interactivo para probar los 5 métodos
├── 🛠️ train_setfit_head.py                # Asistente para crear y entrenar cabezales SetFit en segundos
│
├── 📂 src/
│   └── 📂 business_scope_guardrail/       # Paquete principal del servicio
│       ├── 📄 __init__.py
│       ├── 📄 main.py                     # Definición de rutas FastAPI y ciclo de vida (Lifespan)
│       ├── 📄 classifier.py               # Orquestador de inferencia, scoring y mezcla contextual
│       ├── 📄 model_manager.py            # Carga perezosa (Lazy), Mutex Single-Flight y Auto-Unload
│       ├── 📄 schemas.py                  # Esquemas y validaciones con Pydantic v2
│       ├── 📄 config.py                   # Configuración basada en variables de entorno (BaseSettings)
│       ├── 📄 memory.py                   # Liberación agresiva de memoria de proceso (malloc_trim)
│       │
│       ├── 📂 backends/                   # Motores de clasificación desacoplados
│       │   ├── 📄 __init__.py
│       │   ├── 📄 base.py                 # Interfaz abstracta BaseScopeEngine
│       │   ├── 📄 prototype_engine.py     # Motor dinámico de similitud y anclas Few-Shot
│       │   └── 📄 setfit_engine.py        # Motor SetFit multi-formato (.json, .npz, .joblib, .pkl, .onnx)
│       │
│       ├── 📂 profiles/                   # Gestión Multi-Tenant de dominios comerciales
│       │   ├── 📄 __init__.py
│       │   ├── 📄 registry.py             # Registro thread-safe y persistencia de perfiles
│       │   └── 📄 default_profiles.json   # Perfiles base (Inmobiliaria, Café, Odontología, Viajes, etc.)
│       │
│       └── 📂 assets/                     # Artefactos del modelo
│           ├── 📄 tokenizer.json          # Tokenizador multilingüe en Rust
│           ├── 📄 tokenizer_config.json   # Configuración de vocabulario
│           └── 📂 setfit_models/          # Carpeta de almacenamiento para cabezales SetFit personalizados
│
├── 📂 tests/                              # Suite de pruebas automatizadas (21 pruebas pasando)
│   ├── 📄 test_agnostic_domains.py        # Pruebas en diferentes industrias
│   ├── 📄 test_setfit_engine.py           # Pruebas de registro e inferencia matricial SetFit
│   ├── 📄 test_profile_registry.py        # Pruebas de API CRUD de perfiles (/profiles)
│   ├── 📄 test_context.py                 # Pruebas de resolución de contexto conversacional
│   ├── 📄 test_model_manager.py           # Pruebas de concurrencia y descarga automática de RAM
│   └── 📄 test_api.py                     # Pruebas de endpoints FastAPI (/health, /classify)
│
└── 📂 benchmark/                          # Suite de evaluación empírica
    ├── 📄 dataset_300.json                # Dataset balanceado de 300 muestras (50% ES, 50% EN)
    └── 📄 run_benchmark.py                # Script de medición de métricas F1 y latencia
```

---

## ⚡ Los 5 Métodos de Clasificación

### Método 1: Por Perfil Registrado (`profile_id`)
Ideal para plataformas multi-inquilino (*multi-tenant*) donde cada cliente tiene un identificador preconfigurado (`real_estate`, `coffee_shop`, `dental_clinic`, `travel_agency`, `saas_support`, `baby_products`).

```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{
    "text": "¿Cuánto cuesta el metro cuadrado de un departamento de 2 ambientes?",
    "profile_id": "real_estate"
  }'
```

---

### Método 2: Por Definición Dinámica en Línea (`business_scope`)
Permite definir el ámbito del negocio en lenguaje natural al vuelo dentro de la misma petición:

```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{
    "text": "¿Tienen taladro percutor inalámbrico de 18V?",
    "business_scope": "Ferretería industrial, herramientas eléctricas, maquinarias y tornillos"
  }'
```

---

### Método 3: Con Ejemplos Personalizados (*Few-Shot Anchors*)
Permite enviar anclas específicas para demarcar con exactitud la frontera del negocio:

```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{
    "text": "¿Hacen cambio de pila para reloj automático?",
    "business_scope": "Joyería y relojería de alta gama",
    "examples": {
      "BUSINESS": [
        "precio de reloj suizo",
        "cambio de malla y pila de reloj",
        "mantenimiento de relojes automáticos"
      ],
      "OUT_OF_SCOPE": [
        "venta de repuestos de automóviles",
        "recetas de cocina"
      ]
    }
  }'
```

---

### Método 4: Con Cabezales Especializados SetFit (`setfit_model_id`)
Ejecuta la clasificación utilizando una matriz de pesos lineal entrenada a medida:

```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{
    "text": "¿Cuánto cuesta el pase mensual del gimnasio?",
    "setfit_model_id": "gimnasio_fitness_v1"
  }'
```

---

### Método 5: Contexto Conversacional Multi-Turno (`messages`)
Resuelve preguntas anafóricas o ambiguas (*"¿y cuánto cuesta?"*, *"¿cuál es más liviano?"*) analizando los turnos previos del diálogo:

```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{
    "profile_id": "coffee_shop",
    "messages": [
      {"role": "user", "content": "Hola, busco una cafetera espresso para mi casa."},
      {"role": "assistant", "content": "Tenemos la cafetera Barista Pro y la Compact V2."},
      {"role": "user", "content": "¿Y cuál es más fácil de limpiar?"}
    ]
  }'
```

---

## 📦 Formatos Soportados para Cabezales SetFit

El microservicio detecta y carga automáticamente cualquier modelo colocado en `src/business_scope_guardrail/assets/setfit_models/` en cualquiera de los siguientes formatos:

1. **`.json`**: Matriz de pesos $W$ y sesgo $b$ en texto legible (generado por `train_setfit_head.py`).
2. **`.npz`**: Archivos binarios comprimidos de NumPy (`np.savez`).
3. **`.joblib`**: Modelos serializados de Scikit-Learn (`joblib.dump(clf)`).
4. **`.pkl` / `.pickle`**: Serialización binaria estándar de Python.
5. **`.onnx`**: Grafos neuronales de cabezales independientes evaluados con ONNX Runtime.

---

## 🛠️ Herramientas y Scripts Incluidos

### 1. Creador y Entrenador Rápido de SetFit (`train_setfit_head.py`)
Permite entrenar un cabezal especializado para cualquier negocio en **< 2 segundos**:
```bash
python train_setfit_head.py
```
* **Opción 1**: Usa plantillas listas (Gimnasio / Tienda de Mascotas).
* **Opción 2**: Asistente interactivo paso a paso para escribir tus propios ejemplos.
* **Opción 3**: Carga directa desde un archivo JSON externo.

### 2. Cliente Tester Interactivo (`test_client.py`)
Permite probar interactivamente cualquiera de los 5 métodos desde la terminal:
```bash
python test_client.py
```
Muestra en pantalla el resultado, confianza, latencia en milisegundos y el gráfico de probabilidades por categoría.

---

## 🌐 Referencia de la API REST

### Endpoints Principales

| Método | Endpoint | Descripción |
| :--- | :--- | :--- |
| `GET` | `/health` | Estado del microservicio, memoria RAM consumida (RSS) y perfiles cargados. |
| `POST` | `/classify` | Clasificación de texto o diálogo con cualquiera de los 5 métodos. |
| `GET` | `/profiles` | Lista todos los perfiles de negocio registrados. |
| `POST` | `/profiles` | Crea o actualiza un perfil dinámicamente en caliente. |
| `GET` | `/profiles/{id}` | Obtiene la configuración de un perfil específico. |
| `DELETE` | `/profiles/{id}` | Elimina un perfil del registro. |
| `GET` | `/setfit/models` | Lista los cabezales SetFit disponibles en el sistema. |
| `POST` | `/admin/unload` | Fuerza la descarga inmediata del modelo de la memoria RAM. |

---

## 🐳 Despliegue con Docker y Coolify

### 1. Iniciar con Docker Compose
```bash
docker compose up -d --build
```

### 2. Variables de Entorno Disponibles

| Variable | Valor por Defecto | Descripción |
| :--- | :---: | :--- |
| `PORT` | `8000` | Puerto HTTP del servidor. |
| `BUSINESS_SCOPE_IDLE_TIMEOUT` | `300` | Segundos de inactividad antes de descargar la RAM. |
| `BUSINESS_SCOPE_INTRA_OP_THREADS` | `2` | Hilos de CPU dedicados a operaciones vectoriales. |
| `BUSINESS_SCOPE_INTER_OP_THREADS` | `1` | Hilos entre operadores de ONNX Runtime. |
| `BUSINESS_SCOPE_MAX_LENGTH` | `256` | Longitud máxima de tokens por texto. |
| `BUSINESS_SCOPE_CONTEXT_TURNS` | `5` | Cantidad de turnos de diálogo previos a considerar. |
| `LOG_LEVEL` | `info` | Nivel de registro (`debug`, `info`, `warning`, `error`). |

---

## 🔌 Integración con LiteLLM

```python
import httpx
from litellm.integrations.custom_guardrail import CustomGuardrail

class LiteLLMScopeGuardrail(CustomGuardrail):
    def __init__(self, guardrail_url: str = "http://localhost:8000", profile_id: str = "real_estate"):
        self.guardrail_url = guardrail_url
        self.profile_id = profile_id

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        messages = data.get("messages", [])
        if not messages:
            return

        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.post(
                f"{self.guardrail_url}/classify",
                json={
                    "messages": messages,
                    "profile_id": self.profile_id
                }
            )
            result = resp.json()

        label = result.get("label")
        if label == "OUT_OF_SCOPE":
            raise Exception("Consulta fuera del ámbito comercial de la empresa.")
        elif label == "SENSITIVE":
            raise Exception("Atención: Por favor contacta a un especialista o a emergencias.")

# Uso en LiteLLM:
# litellm.custom_guardrail = LiteLLMScopeGuardrail(profile_id="real_estate")
```

---

## 🧪 Pruebas Automatizadas

Para ejecutar la suite completa de 21 pruebas unitarias y de integración:

```bash
pytest tests/ -v
```

---

## 📄 Licencia

Este proyecto está bajo la Licencia **MIT**. Eres libre de usarlo, modificarlo y distribuirlo para fines comerciales o personales.
