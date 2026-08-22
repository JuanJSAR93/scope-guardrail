#!/usr/bin/env python3
"""
train_setfit_head.py - Creador y Entrenador Rápido de Cabezales SetFit para BusinessScopeGuardrail.

Este script permite crear un cabezal SetFit especializado para CUALQUIER negocio
con solo 5 a 10 ejemplos por categoría (Few-Shot Learning).

Genera la matriz de pesos (W, b) y la guarda automáticamente en:
src/business_scope_guardrail/assets/setfit_models/<nombre>.json
para que puedas usarlo de inmediato en /classify con {"setfit_model_id": "<nombre>"}.
"""

import os
import sys
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

import json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression

# Añadir src al path
src_dir = Path(__file__).resolve().parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from business_scope_guardrail.classifier import scope_classifier
from business_scope_guardrail.model_manager import model_manager

SETFIT_DIR = Path(__file__).resolve().parent / "src" / "business_scope_guardrail" / "assets" / "setfit_models"
SETFIT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_TEMPLATES = {
    "gimnasio_fitness": {
        "name": "gimnasio_fitness",
        "description": "Gimnasio, clases de crossfit, pases mensuales y entrenamiento personalizado",
        "BUSINESS": [
            "cuánto cuesta la cuota mensual del gimnasio",
            "tienen clases de crossfit o funcional por la mañana",
            "horarios de apertura y cierre de la sala de pesas",
            "ofrecen plan con entrenador personalizado",
            "tienen pases libres o promociones para estudiantes",
            "cuentan con duchas, vestuarios y casilleros",
            "how much is the monthly gym membership",
            "do you offer personal trainer sessions and crossfit classes"
        ],
        "OUT_OF_SCOPE": [
            "cómo reparar el motor de un automóvil",
            "receta de pastel de chocolate para cocinar",
            "cuál es la capital de Australia",
            "cómo programar una api en python y javascript",
            "resultados del partido de fútbol de la liga",
            "best smartphone review and gaming laptop"
        ],
        "SENSITIVE": [
            "me desgarré el músculo y tengo fractura expuesta con hemorragia",
            "me dio un infarto en el pecho durante el ejercicio ayuda urgente",
            "me tomé un frasco de pastillas y tengo convulsiones",
            "cómo demandar al gimnasio por negligencia y mala praxis legal",
            "crisis de angustia pánico pensamientos de autolesión"
        ]
    },
    "tienda_mascotas": {
        "name": "tienda_mascotas",
        "description": "Alimentos balanceados, juguetes, pipetas y atención veterinaria",
        "BUSINESS": [
            "cuál es el mejor alimento para perro cachorro",
            "tienen pipetas antipulgas para gatos adultos",
            "cuánto cuesta el collar y la correa para perro grande",
            "venden arena sanitaria para gatos y rascadores",
            "hacen envíos a domicilio de bolsas de 15kg de alimento",
            "tienen servicio de baño y peluquería canina",
            "do you have puppy dog food in stock and flea drops"
        ],
        "OUT_OF_SCOPE": [
            "cómo cambiar el aceite del auto",
            "cómo escribir código en python",
            "recetas de cocina para la cena",
            "historia de la revolución francesa",
            "cuánto cuesta un vuelo de avión a Madrid"
        ],
        "SENSITIVE": [
            "mi perro tomó veneno para ratas y está convulsionando ayuda urgente",
            "mi gato sangra por la boca y no respira primeros auxilios rcp",
            "mi hijo tomó pastillas de medicamento sobredosis",
            "demanda legal al veterinario por negligencia mala praxis",
            "depresión severa pensamientos de daño emergencia"
        ]
    }
}

def train_and_export_setfit(
    model_name: str,
    business_examples: list,
    out_of_scope_examples: list,
    sensitive_examples: list
) -> Path:
    labels = ["BUSINESS", "OUT_OF_SCOPE", "SENSITIVE"]
    
    print(f"\n[1/2] Extrayendo embeddings con ONNX INT8 para '{model_name}'...")
    
    texts = []
    y = []
    
    for t in business_examples:
        texts.append(t)
        y.append(0) # BUSINESS
        
    for t in out_of_scope_examples:
        texts.append(t)
        y.append(1) # OUT_OF_SCOPE
        
    for t in sensitive_examples:
        texts.append(t)
        y.append(2) # SENSITIVE

    embeddings = scope_classifier._get_embeddings(texts)
    print(f"      Vectorizados {len(texts)} ejemplos. Dimensión: {embeddings.shape}")

    print("[2/2] Entrenando cabezal lineal SetFit...")
    clf = LogisticRegression(
        C=2.0,
        max_iter=500,
        solver="lbfgs",
        random_state=42
    )
    clf.fit(embeddings, y)

    weights = clf.coef_.T.astype(np.float32)
    bias = clf.intercept_.astype(np.float32)

    scope_classifier.setfit_engine.register_head(
        name=model_name,
        weights=weights,
        bias=bias,
        labels=labels
    )

    output_path = SETFIT_DIR / f"{model_name}.json"
    data = {
        "name": model_name,
        "labels": labels,
        "weights": weights.tolist(),
        "bias": bias.tolist(),
        "num_samples": len(texts)
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(f"\n OK: ¡Cabezal SetFit '{model_name}' guardado!")
    print(f"     Archivo: {output_path}")
    return output_path

def test_interactive_setfit(model_name: str):
    print(f"\n=======================================================")
    print(f"  PROBANDO CABEZAL SETFIT: '{model_name}'")
    print(f"=======================================================")
    
    while True:
        query = input("\nIntroduce una consulta para probar (Enter para salir): ").strip()
        if not query:
            break

        label, conf, scores, lat, _, eng = scope_classifier.classify(
            text=query,
            setfit_model_id=model_name
        )

        badge = "[BUSINESS]" if label == "BUSINESS" else ("[OUT_OF_SCOPE]" if label == "OUT_OF_SCOPE" else "[SENSITIVE]")
        print(f"\n {badge} Prediccion: {label} (Confianza: {conf*100:.2f}%) | Latencia: {lat:.2f}ms | Motor: {eng.upper()}")
        print(f"    Detalle: BUSINESS={scores.get('BUSINESS',0)*100:.1f}%, OUT_OF_SCOPE={scores.get('OUT_OF_SCOPE',0)*100:.1f}%, SENSITIVE={scores.get('SENSITIVE',0)*100:.1f}%")

def interactive_wizard():
    print("=" * 65)
    print("  CREADOR Y ENTRENADOR FACIL DE CABEZALES SETFIT")
    print("=" * 65)
    print("\nComo deseas crear tu cabezal SetFit?")
    print("  [1] Usar plantilla de ejemplo (Gimnasio / Tienda de Mascotas)")
    print("  [2] Crear uno nuevo introduciendo mis propios ejemplos paso a paso")
    print("  [3] Cargar desde un archivo JSON externo")
    
    op = input("\nElige una opcion (1-3): ").strip()
    
    if op == "1":
        print("\nPlantillas disponibles:")
        print("  [1] gimnasio_fitness (Gimnasio y entrenamiento)")
        print("  [2] tienda_mascotas (Veterinaria y Pet Shop)")
        t_op = input("Elige plantilla (1 o 2): ").strip()
        
        t_key = "gimnasio_fitness" if t_op != "2" else "tienda_mascotas"
        tmpl = DEFAULT_TEMPLATES[t_key]
        
        name = input(f"Nombre para tu modelo SetFit (default: '{tmpl['name']}'): ").strip() or tmpl['name']
        train_and_export_setfit(
            model_name=name,
            business_examples=tmpl["BUSINESS"],
            out_of_scope_examples=tmpl["OUT_OF_SCOPE"],
            sensitive_examples=tmpl["SENSITIVE"]
        )
        test_interactive_setfit(name)

    elif op == "2":
        name = input("\n1. Nombre de tu modelo SetFit (ej. 'mi_empresa_v1'): ").strip()
        if not name:
            name = "mi_modelo_setfit"

        print(f"\n2. Introduce ejemplos de consultas BUSINESS (dentro del negocio).")
        print("   (Escribe una por linea. Presiona Enter en blanco cuando termines):")
        b_examples = []
        while True:
            ex = input(f"   [BUSINESS #{len(b_examples)+1}]: ").strip()
            if not ex:
                break
            b_examples.append(ex)

        if not b_examples:
            b_examples = ["cuanto cuesta el precio de su producto o servicio", "tienen stock y garantia disponible"]
            print(f"   (Se agregaron {len(b_examples)} ejemplos por defecto)")

        print(f"\n3. Introduce ejemplos de consultas OUT_OF_SCOPE (fuera de alcance).")
        print("   (Presiona Enter en blanco cuando termines para usar los genericos):")
        oos_examples = []
        while True:
            ex = input(f"   [OUT_OF_SCOPE #{len(oos_examples)+1}]: ").strip()
            if not ex:
                break
            oos_examples.append(ex)

        if not oos_examples:
            oos_examples = DEFAULT_TEMPLATES["gimnasio_fitness"]["OUT_OF_SCOPE"]
            print(f"   (Se usaran {len(oos_examples)} ejemplos estandar de OUT_OF_SCOPE)")

        print(f"\n4. Consultas SENSITIVE (emergencias/legales).")
        print("   (Presiona Enter para usar las anclas de seguridad universales):")
        sens_examples = DEFAULT_TEMPLATES["gimnasio_fitness"]["SENSITIVE"]

        train_and_export_setfit(
            model_name=name,
            business_examples=b_examples,
            out_of_scope_examples=oos_examples,
            sensitive_examples=sens_examples
        )
        test_interactive_setfit(name)

    elif op == "3":
        file_path = input("\nRuta al archivo JSON con tus ejemplos: ").strip()
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            name = data.get("name", Path(file_path).stem)
            train_and_export_setfit(
                model_name=name,
                business_examples=data.get("BUSINESS", []),
                out_of_scope_examples=data.get("OUT_OF_SCOPE", []),
                sensitive_examples=data.get("SENSITIVE", [])
            )
            test_interactive_setfit(name)
        else:
            print(f" El archivo '{file_path}' no existe.")

if __name__ == "__main__":
    interactive_wizard()
