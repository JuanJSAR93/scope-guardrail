# BusinessScopeGuardrail 🛡️

**BusinessScopeGuardrail** es un microservicio open source **completamente agnóstico del dominio de negocio**, ultra-ligero y optimizado para CPU. Clasifica consultas de usuario en tres categorías:
- `BUSINESS`: Consultas comerciales relacionadas con el negocio (configurable por texto, ejemplos, perfiles o cabezales SetFit).
- `OUT_OF_SCOPE`: Mensajes o conversaciones fuera del ámbito comercial.
- `SENSITIVE`: Emergencias médicas, dosificación de medicamentos, intoxicaciones o reclamaciones legales que requieren tratamiento especial.

Construido específicamente para ejecutarse en contenedores Docker sobre **Coolify**, sin dependencias de GPU ni PyTorch en producción, con descarga automática de memoria tras inactividad (**Auto-Unload a los 300s**) y listo para integrarse con **LiteLLM** como Custom Guardrail.

---

## 🚀 Características Principales

- **100% Agnóstico de Dominio**: Soporta cualquier industria (inmobiliarias, cafeterías, e-commerce, clínicas odontológicas, ferreterías, SaaS, agencias de viaje, etc.).
- **Soporte para Cabezales Especializados SetFit**: Compatible con clasificadores lineales / cabezales SetFit (`(1, 384) x W + b`) con latencia de inferencia de **< 0.2 ms**.
- **Registro de Perfiles Multi-Dominio (`/profiles`)**: Gestión dinámica de múltiples ámbitos de negocio vía API o archivos JSON.
- **Inferencia Ultra-Rápida en CPU**: Latencia P50 de **~8 ms** utilizando ONNX Runtime INT8.
- **Auto-Unload Inteligente**: Libera la memoria del modelo automáticamente tras 300 segundos de inactividad, recuperando >400 MB de RAM.
- **Protección Single-Flight**: Evita cargas redundantes del modelo si concurren varias peticiones simultáneas durante el arranque en frío.
- **Multilingüe**: Excelente precisión en español e inglés, tolerante a faltas de ortografía (*typos*), *Spanglish* y frases cortas.
- **Contexto Conversacional**: Capacidad de analizar los últimos N turnos del diálogo para resolver preguntas anafóricas (*"¿y cuánto cuesta?"*, *"¿cuál es más liviano?"*).
- **Imagen Docker Mínima**: Menos de **180 MB** al no incluir PyTorch ni librerías de CUDA.

---

## 🛠️ Modos de Clasificación

### Modo 1: Por Perfil Registrado (`profile_id`)
```json
POST /classify
{
  "text": "¿Cuánto cuesta el metro cuadrado de un departamento de 2 ambientes?",
  "profile_id": "real_estate"
}
```

### Modo 2: Por Definición Dinámica en Línea (`business_scope`)
```json
POST /classify
{
  "text": "¿Tienen café de especialidad de Etiopía tostado en grano?",
  "business_scope": "Cafetería de especialidad, venta de café en grano y métodos de filtrado"
}
```

### Modo 3: Con Ejemplos Específicos Few-Shot (`examples`)
```json
POST /classify
{
  "text": "¿Tienen taladro percutor de 18V?",
  "business_scope": "Ferretería industrial",
  "examples": {
    "BUSINESS": ["precio de amoladora", "taladros y tornillos"],
    "OUT_OF_SCOPE": ["recetas de cocina", "cómo programar en python"]
  }
}
```

### Modo 4: Con Cabezal Especializado SetFit (`setfit_model_id`)
```json
POST /classify
{
  "text": "Consulta clasificada por cabezal SetFit",
  "setfit_model_id": "mi_modelo_setfit_v1"
}
```

---

## 🌐 Gestión de Perfiles de Negocio (`/profiles`)

- `GET /profiles`: Lista todos los perfiles registrados.
- `GET /profiles/{id}`: Obtiene el detalle de un perfil específico.
- `POST /profiles`: Registra o actualiza un perfil dinámicamente:
  ```json
  POST /profiles
  {
    "id": "pet_shop",
    "name": "Tienda de Mascotas",
    "business_scope": "Alimentos balanceados, juguetes y atención veterinaria",
    "examples": {
      "BUSINESS": ["precio de alimento para perro", "pipetas antipulgas"]
    }
  }
  ```
- `DELETE /profiles/{id}`: Elimina un perfil.

---

## 🐳 Despliegue con Docker y Coolify

```bash
# Compilar y ejecutar localmente
docker compose up -d --build
```

### Variables de Entorno

| Variable | Valor por Defecto | Descripción |
| :--- | :---: | :--- |
| `PORT` | `8000` | Puerto del servidor web. |
| `BUSINESS_SCOPE_IDLE_TIMEOUT` | `300` | Segundos de inactividad antes de descargar el modelo de la memoria RAM. |
| `BUSINESS_SCOPE_INTRA_OP_THREADS` | `2` | Hilos internos para operaciones de ONNX Runtime. |
| `BUSINESS_SCOPE_INTER_OP_THREADS` | `1` | Hilos de paralelismo entre operadores. |
| `BUSINESS_SCOPE_MAX_LENGTH` | `256` | Longitud máxima de tokens en la vectorización. |
| `BUSINESS_SCOPE_CONTEXT_TURNS` | `5` | Número de turnos de diálogo previos a concatenar. |
| `LOG_LEVEL` | `info` | Nivel de logging (`debug`, `info`, `warning`, `error`). |

---

## 🧪 Pruebas Automatizadas

```bash
pytest tests/ -v
```
*(21 pruebas automatizadas cubriendo dominios agnósticos, perfiles dinámicos, SetFit, concurrencia y auto-unload).*

---

## 📄 Licencia

Este proyecto está bajo la Licencia MIT.
