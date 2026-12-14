#!/usr/bin/env python3
# Northpharm - comparador factura vs SIFACO con Gemini API (v2).
# Mejoras: imágenes etiquetadas por grupo, lectura separada de cada fuente,
# emparejado de productos por IA (solo texto) y comparación de cantidades en Python.

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, base64, urllib.request, urllib.error, os, secrets, time

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "config.json"
HOST, PORT = "0.0.0.0", int(os.environ.get("PORT", "8765"))
# Modelo para LEER imágenes (el más importante) y modelo para EMPAREJAR (solo texto).
# Se pueden cambiar sin tocar el código: variables GEMINI_MODEL_READ / GEMINI_MODEL_MATCH.
MODEL_READ = os.environ.get("GEMINI_MODEL_READ", "gemini-2.5-pro")
MODEL_MATCH = os.environ.get("GEMINI_MODEL_MATCH", "gemini-2.5-flash")
MAX_BODY = 40 * 1024 * 1024
MAX_IMG = 10 * 1024 * 1024


def read_key():
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    if not CONFIG.exists():
        return ""
    try:
        return json.loads(CONFIG.read_text(encoding="utf-8")).get("api_key", "")
    except Exception:
        return ""


class UserError(Exception):
    def __init__(self, msg, code=400):
        super().__init__(msg)
        self.code = code


# ---------------------------------------------------------------- Gemini
def call_gemini(key, model, parts, temperature=0.0):
    body = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    last = None
    for attempt in range(3):
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": key}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.loads(r.read().decode("utf-8"))
            cand = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in cand if not p.get("thought")).strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            return json.loads(text)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(detail).get("error", {}).get("message", detail)
            except Exception:
                pass
            last = UserError(f"Google no pudo procesar la solicitud ({model}): {detail}", 502)
            if e.code in (429, 500, 503) and attempt < 2:
                time.sleep(3 * (attempt + 1))
                continue
            raise last
        except (KeyError, IndexError, json.JSONDecodeError) as e:
            last = UserError(f"La IA devolvió una respuesta inválida ({model}). Probá de nuevo.", 502)
            if attempt < 2:
                continue
            raise last
    raise last


def image_parts(images, label):
    parts = []
    n = len(images)
    for i, item in enumerate(images, 1):
        mime = str(item.get("mime_type", "image/jpeg"))
        data = str(item.get("data", ""))
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            raise UserError("Formato de imagen no admitido.")
        try:
            decoded = base64.b64decode(data, validate=True)
        except Exception:
            raise UserError("Una imagen llegó en un formato inválido.")
        if len(decoded) > MAX_IMG:
            raise UserError("Una imagen pesa demasiado. Probá con una foto más liviana.", 413)
        parts.append({"text": f"[{label} - imagen {i} de {n}]"})
        parts.append({"inline_data": {"mime_type": mime, "data": data}})
    return parts


# ---------------------------------------------------------------- Prompts
COMMON = """Reglas de lectura:
- Transcribí EXACTAMENTE lo que se ve, renglón por renglón, sin saltear ninguno. Una fila por cada renglón de producto.
- Si las imágenes son varias páginas o capturas, pueden solaparse: si el mismo renglón aparece repetido por solapamiento, incluilo una sola vez.
- Distinguí bien la columna de CANTIDAD de las columnas de precio, descuento, IVA e importe. Nunca uses un importe como cantidad.
- Los números argentinos usan punto para miles y coma para decimales (1.234,50). Devolvelos como número con punto decimal (1234.50).
- Si un dato no se lee con certeza, devolvé null y explicalo en "dudas". Nunca inventes ni estimes.
- Devolvé SOLO JSON válido."""

PROMPT_FACTURA = """Sos un lector experto de facturas y remitos de droguerías argentinas.
Las imágenes son la FACTURA/VALE DEL PROVEEDOR.

""" + COMMON + """

Datos extra:
- "pedido": buscá el rótulo "Pedido:" y extraé el nombre que sigue, sin códigos entre paréntesis. Ej: "Pedido: VALES :) (DIG20712.PDT)" -> "VALES". Si no se distingue, null.
- "bonificacion": unidades SIN CARGO del renglón, solo si están claramente indicadas; si no, 0.

Estructura:
{"nro_factura": string|null, "proveedor": string|null, "pedido": string|null, "total": number|null,
 "items": [{"codigo": string|null, "descripcion": string, "cantidad": number|null, "bonificacion": number}],
 "dudas": [string]}"""

PROMPT_SIFACO = """Sos un lector experto de pantallas del sistema SIFACO (ingreso de mercadería de farmacia).
Las imágenes son CAPTURAS DEL INGRESO EN SIFACO.

""" + COMMON + """

Datos extra:
- "concepto": texto del campo de concepto/operación seleccionado, tal como aparece. No lo confundas con "Orden de compra" de otros textos.

Estructura:
{"proveedor": string|null, "concepto": string|null, "total": number|null,
 "items": [{"codigo": string|null, "descripcion": string, "cantidad": number|null}],
 "dudas": [string]}"""

PROMPT_MATCH = """Sos un auditor de recepción de mercadería de una farmacia argentina.
Te paso dos listas ya transcriptas: renglones de la FACTURA y renglones de SIFACO, cada uno con un índice.
Emparejá los renglones que son el MISMO producto, aunque los nombres estén abreviados o escritos distinto, SOLO si coinciden razonablemente droga/ingrediente, concentración, forma farmacéutica, presentación, unidades por envase y laboratorio/marca cuando figure. Si hay una diferencia relevante, NO los emparejes.
Un producto puede estar en varios renglones de un lado: en ese caso ponelos todos en la misma pareja.
Cada índice debe aparecer en exactamente una pareja. Los renglones sin par van con la otra lista vacía.
Si el emparejamiento es dudoso, poné "seguro": false y explicá por qué en "nota".

Devolvé SOLO JSON:
{"pares": [{"producto": string, "factura_idx": [int], "sifaco_idx": [int], "seguro": boolean, "nota": string}]}

FACTURA:
%s

SIFACO:
%s"""


# ---------------------------------------------------------------- Lógica
def num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def compare(factura, sifaco, pares):
    f_items = factura.get("items") or []
    s_items = sifaco.get("items") or []
    used_f, used_s = set(), set()
    out = []
    for p in pares:
        fi = [i for i in (p.get("factura_idx") or []) if isinstance(i, int) and 0 <= i < len(f_items) and i not in used_f]
        si = [i for i in (p.get("sifaco_idx") or []) if isinstance(i, int) and 0 <= i < len(s_items) and i not in used_s]
        if not fi and not si:
            continue
        used_f.update(fi); used_s.update(si)
        out.append(build_row(p.get("producto"), f_items, s_items, fi, si, p.get("seguro", True), p.get("nota") or ""))
    # Renglones que la IA no emparejó: se marcan para revisar.
    for i in range(len(f_items)):
        if i not in used_f:
            out.append(build_row(None, f_items, s_items, [i], [], False, "No fue emparejado con ningún renglón de SIFACO."))
    for i in range(len(s_items)):
        if i not in used_s:
            out.append(build_row(None, f_items, s_items, [], [i], False, "No fue emparejado con ningún renglón de la factura."))
    return out


def build_row(nombre, f_items, s_items, fi, si, seguro, nota):
    nombre = nombre or (f_items[fi[0]].get("descripcion") if fi else s_items[si[0]].get("descripcion")) or "Sin identificar"
    notas = [nota] if nota else []
    f_units = s_units = None
    unknown = False
    if fi:
        vals = [num(f_items[i].get("cantidad")) for i in fi]
        if any(v is None for v in vals):
            unknown = True
        f_units = sum(v for v in vals if v is not None)
        bonus = sum(num(f_items[i].get("bonificacion")) or 0 for i in fi)
        if bonus:
            f_units += bonus
            notas.append(f"Incluye {bonus:g} unidad(es) sin cargo.")
    else:
        f_units = 0
    if si:
        vals = [num(s_items[i].get("cantidad")) for i in si]
        if any(v is None for v in vals):
            unknown = True
        s_units = sum(v for v in vals if v is not None)
    else:
        s_units = 0
    if unknown:
        res = "REVISAR"; notas.append("Hay una cantidad ilegible.")
    elif not fi:
        res = "SOBRA EN SIFACO"
    elif not si:
        res = "FALTA EN SIFACO"
    elif f_units != s_units:
        res = "CANTIDAD DISTINTA"
    else:
        res = "OK"
    if not seguro and res == "OK":
        res = "REVISAR"
        notas.append("Cantidades iguales, pero el emparejamiento es dudoso.")
    elif not seguro:
        notas.append("Emparejamiento dudoso: verificá a mano.")
    return {"producto": nombre, "unidades_factura": f_units, "unidades_sifaco": s_units,
            "resultado": res, "nota": " ".join(n for n in notas if n)}


def run_comparison(key, inv_imgs, sif_imgs):
    inv_parts = [{"text": PROMPT_FACTURA}] + image_parts(inv_imgs, "FACTURA DEL PROVEEDOR")
    sif_parts = [{"text": PROMPT_SIFACO}] + image_parts(sif_imgs, "INGRESO EN SIFACO")
    with ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(call_gemini, key, MODEL_READ, inv_parts)
        fb = ex.submit(call_gemini, key, MODEL_READ, sif_parts)
        factura, sifaco = fa.result(), fb.result()

    def listar(items, extra):
        return "\n".join(
            f"[{i}] cod={it.get('codigo')} | {it.get('descripcion')} | cant={it.get('cantidad')}" + (f" | bonif={it.get('bonificacion')}" if extra else "")
            for i, it in enumerate(items)) or "(vacía)"

    f_items, s_items = factura.get("items") or [], sifaco.get("items") or []
    pares = []
    if f_items or s_items:
        m = call_gemini(key, MODEL_MATCH, [{"text": PROMPT_MATCH % (listar(f_items, True), listar(s_items, False))}])
        pares = m.get("pares") or []
    items = compare(factura, sifaco, pares)

    concepto = sifaco.get("concepto")
    if isinstance(concepto, str) and concepto.strip():
        estado = "OK" if " ".join(concepto.upper().split()) == "COMPRA" else "DIFERENTE"
    else:
        estado = "REVISAR"
    pedido = factura.get("pedido")
    if isinstance(pedido, str):
        pedido = pedido.strip().strip(" :;.-") or None
    dudas = [f"Factura: {d}" for d in factura.get("dudas") or []] + [f"SIFACO: {d}" for d in sifaco.get("dudas") or []]
    return {
        "nro_factura": factura.get("nro_factura"),
        "proveedor_factura": factura.get("proveedor"),
        "proveedor_sifaco": sifaco.get("proveedor"),
        "concepto_sifaco": concepto, "estado_concepto_sifaco": estado,
        "pedido": pedido,
        "total_factura": num(factura.get("total")), "total_sifaco": num(sifaco.get("total")),
        "items": items, "dudas": dudas,
    }


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    def authorized(self):
        expected = os.environ.get("ACCESS_PASSWORD", "")
        supplied = self.headers.get("X-Access-Password", "")
        return bool(expected) and secrets.compare_digest(supplied, expected)

    def require_auth(self):
        if not self.authorized():
            self.send_json(401, {"error": "Contraseña incorrecta o faltante."})
            return False
        return True

    def send_json(self, code, data):
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/api/status":
            if not self.require_auth(): return
            self.send_json(200, {"configured": bool(read_key())})
            return
        if self.path in ("/", "/index.html"):
            data = (ROOT / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_error(404)

    def do_POST(self):
        if self.path not in ("/api/compare", "/api/key"):
            self.send_error(404)
            return
        if not self.require_auth(): return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY:
            self.send_json(413, {"error": "El envío está vacío o es demasiado grande. Probá con menos fotos."})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self.send_json(400, {"error": "No se pudo leer la solicitud."})
            return

        if self.path == "/api/key":
            k = str(payload.get("api_key", "")).strip()
            if len(k) < 15:
                self.send_json(400, {"error": "La clave parece incompleta."})
                return
            CONFIG.write_text(json.dumps({"api_key": k}, ensure_ascii=False), encoding="utf-8")
            try: CONFIG.chmod(0o600)
            except Exception: pass
            self.send_json(200, {"ok": True})
            return

        key = read_key()
        if not key:
            self.send_json(400, {"error": "Primero configurá tu clave de Google AI Studio."})
            return
        inv, sif = payload.get("invoice", []), payload.get("sifaco", [])
        if not inv or not sif or len(inv) + len(sif) > 10:
            self.send_json(400, {"error": "Cargá al menos una imagen de cada grupo, hasta 10 en total."})
            return
        try:
            self.send_json(200, {"result": run_comparison(key, inv, sif)})
        except UserError as e:
            self.send_json(e.code, {"error": str(e)})
        except Exception as e:
            self.send_json(502, {"error": f"No se pudo completar la comparación. {e}"})

    def log_message(self, fmt, *args):
        print("[Northpharm]", fmt % args)


if __name__ == "__main__":
    print(f"\nNorthpharm - Control de facturas\nModelo lectura: {MODEL_READ} | emparejado: {MODEL_MATCH}\nAbrí: http://{HOST}:{PORT}\nCtrl+C para cerrar.\n")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
