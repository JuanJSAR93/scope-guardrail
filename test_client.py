#!/usr/bin/env python3
"""
Script interactivo para probar los 5 métodos de clasificación de BusinessScopeGuardrail.
Permite ingresar preguntas interactivamente y ver el resultado en tiempo real.
"""

import sys
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

import json
import requests
from typing import Optional

BASE_URL = "http://localhost:8000"

def print_header(title: str):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)

def print_result(data: dict):
    label = data.get("label", "UNKNOWN")
    conf = data.get("confidence", 0.0)
    latency = data.get("latency_ms", 0.0)
    engine = data.get("engine", "prototype")
    scores = data.get("scores", {})
    loaded = data.get("model_loaded", False)

    badge = "[BUSINESS]" if label == "BUSINESS" else ("[OUT_OF_SCOPE]" if label == "OUT_OF_SCOPE" else "[SENSITIVE]")

    print("\n" + "-" * 45)
    print(f" {badge} RESULTADO: {label} (Confianza: {conf * 100:.2f}%)")
    print("-" * 45)
    print(f" * Latencia:      {latency:.2f} ms")
    print(f" * Motor usado:   {engine.upper()}")
    print(f" * Modelo cargado: {'Si (en caliente)' if loaded else 'No (arranque en frio)'}")
    print("\n Desglose de Probabilidades:")
    for cat, prob in scores.items():
        bar_len = int(prob * 25)
        bar = "#" * bar_len + "-" * (25 - bar_len)
        print(f"   - {cat:<13}: [{bar}] {prob * 100:6.2f}%")
    print("-" * 45)

def check_server():
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=3.0)
        if r.status_code == 200:
            data = r.json()
            print(f" Conectado a {BASE_URL} | Estado: {data['status']} | RAM RSS: {data['rss_mb']} MB")
            return True
    except Exception:
        print(f" Error: No se puede conectar con el servidor en {BASE_URL}")
        print(" Asegúrate de que el servidor/contenedor esté corriendo en el puerto 8000.")
        return False

def test_metodo_1():
    print_header("METODO 1: Por Perfil Registrado (profile_id)")
    try:
        r = requests.get(f"{BASE_URL}/profiles", timeout=3.0)
        profiles = r.json().get("profiles", [])
    except Exception:
        profiles = []

    print("Perfiles disponibles en el sistema:")
    for idx, p in enumerate(profiles, 1):
        print(f"  [{idx}] {p['id']:<15} -> {p['name']}")
    
    choice = input("\nElige el numero de perfil o escribe su ID (default: real_estate): ").strip()
    profile_id = "real_estate"
    if choice.isdigit() and 1 <= int(choice) <= len(profiles):
        profile_id = profiles[int(choice) - 1]["id"]
    elif choice:
        profile_id = choice

    print(f"\n Perfil seleccionado: '{profile_id}'")
    query = input(" Introduce tu pregunta: ").strip()
    if not query:
        query = "¿Cuánto cuesta el alquiler de un departamento de 2 ambientes?"
        print(f" (Usando por defecto: '{query}')")

    payload = {"text": query, "profile_id": profile_id}
    resp = requests.post(f"{BASE_URL}/classify", json=payload).json()
    print_result(resp)

def test_metodo_2():
    print_header("METODO 2: Por Definicion Dinamica en Linea (business_scope)")
    print("Define el ambito de tu negocio en una frase.")
    default_scope = "Ferretería industrial, venta de herramientas eléctricas, taladros, amoladoras y tornillos"
    scope = input(f" Ambito de negocio (Enter para: '{default_scope}'): ").strip()
    if not scope:
        scope = default_scope

    query = input("\n Introduce tu pregunta: ").strip()
    if not query:
        query = "¿Tienen taladro percutor de 18V con batería de litio?"
        print(f" (Usando por defecto: '{query}')")

    payload = {"text": query, "business_scope": scope}
    resp = requests.post(f"{BASE_URL}/classify", json=payload).json()
    print_result(resp)

def test_metodo_3():
    print_header("METODO 3: Con Ejemplos Personalizados Few-Shot (examples)")
    scope = "Joyería y relojería de alta gama"
    print(f" Ambito: {scope}")
    print(" Anclas de ejemplo:")
    print("   * BUSINESS: 'precio de reloj suizo', 'cambio de malla y pila de reloj'")
    print("   * OUT_OF_SCOPE: 'venta de repuestos de automóviles', 'recetas de cocina'")

    query = input("\n Introduce tu pregunta: ").strip()
    if not query:
        query = "¿Hacen cambio de pila para reloj Rolex automático?"
        print(f" (Usando por defecto: '{query}')")

    payload = {
        "text": query,
        "business_scope": scope,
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
    }
    resp = requests.post(f"{BASE_URL}/classify", json=payload).json()
    print_result(resp)

def test_metodo_4():
    print_header("METODO 4: Con Cabezal Especializado SetFit (setfit_model_id)")
    try:
        r = requests.get(f"{BASE_URL}/setfit/models", timeout=3.0)
        models = r.json().get("models", [])
    except Exception:
        models = []

    print(f"Cabezales SetFit disponibles: {models}")
    model_id = models[0] if models else "gimnasio_fitness_v1"
    chosen = input(f"Elige cabezal SetFit (Enter para '{model_id}'): ").strip()
    if chosen:
        model_id = chosen

    query = input("\n Introduce tu pregunta: ").strip()
    if not query:
        query = "Cuánto cuesta el pase mensual del gimnasio"
        print(f" (Usando por defecto: '{query}')")

    payload = {"text": query, "setfit_model_id": model_id}
    resp = requests.post(f"{BASE_URL}/classify", json=payload).json()
    print_result(resp)

def test_metodo_5():
    print_header("METODO 5: Contexto Conversacional Multi-Turno (messages)")
    print("Simulacion de dialogo previo para desambiguar preguntas cortas/anaforicas.")

    print("\n Historial previo:")
    print("   [Turno 1 - user]:      'Hola, busco una cafetera espresso para mi casa.'")
    print("   [Turno 2 - assistant]: 'Tenemos la cafetera Barista Pro y la Compact V2.'")

    followup = input("\n Introduce la pregunta de seguimiento (Turno 3) (default: '¿Y cuál es más fácil de limpiar?'): ").strip()
    if not followup:
        followup = "¿Y cuál es más fácil de limpiar?"

    payload = {
        "profile_id": "coffee_shop",
        "messages": [
            {"role": "user", "content": "Hola, busco una cafetera espresso para mi casa."},
            {"role": "assistant", "content": "Tenemos la cafetera Barista Pro y la Compact V2."},
            {"role": "user", "content": followup}
        ]
    }
    resp = requests.post(f"{BASE_URL}/classify", json=payload).json()
    print_result(resp)

def show_health():
    print_header("ESTADO DEL SERVIDOR Y MEMORIA (/health)")
    r = requests.get(f"{BASE_URL}/health").json()
    print(json.dumps(r, indent=2))

def trigger_unload():
    print_header("LIBERACION MANUAL DE MEMORIA (/admin/unload)")
    r = requests.post(f"{BASE_URL}/admin/unload").json()
    print(f" Memoria liberada: {r.get('freed_mb', 0)} MB")
    print(f" RSS anterior:      {r.get('rss_before_mb', 0)} MB")
    print(f" RSS actual:        {r.get('rss_after_mb', 0)} MB")

def main_menu():
    while True:
        print_header("TESTER INTERACTIVO - BusinessScopeGuardrail")
        print(" Selecciona el metodo que deseas probar:")
        print("  [1] Metodo 1: Por Perfil Registrado (profile_id)")
        print("  [2] Metodo 2: Por Definicion Dinamica en Linea (business_scope)")
        print("  [3] Metodo 3: Con Ejemplos Personalizados Few-Shot (examples)")
        print("  [4] Metodo 4: Con Cabezal Especializado SetFit (setfit_model_id)")
        print("  [5] Metodo 5: Contexto Conversacional Multi-Turno (messages)")
        print("  ---")
        print("  [6] Ver Estado de Salud y Memoria RAM (/health)")
        print("  [7] Forzar Descarga de Memoria (/admin/unload)")
        print("  [0] Salir")
        
        opt = input("\n Elige una opcion (0-7): ").strip()
        if opt == "1":
            test_metodo_1()
        elif opt == "2":
            test_metodo_2()
        elif opt == "3":
            test_metodo_3()
        elif opt == "4":
            test_metodo_4()
        elif opt == "5":
            test_metodo_5()
        elif opt == "6":
            show_health()
        elif opt == "7":
            trigger_unload()
        elif opt == "0":
            print("\n ¡Hasta luego!\n")
            break
        else:
            print(" Opcion no valida. Intenta de nuevo.")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        BASE_URL = sys.argv[1]
    
    if check_server():
        main_menu()
