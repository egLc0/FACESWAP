
from flask import Flask, render_template, request, send_file, jsonify
import os, uuid
from faceswap import swap_faces

app = Flask(__name__)
os.makedirs("uploads", exist_ok=True)
os.makedirs("results", exist_ok=True)

@app.get("/")
def index():
    return render_template("index.html")

@app.post("/api/swap")
def api_swap():
    if "source" not in request.files or "target" not in request.files:
        return jsonify({"error": "source and target required"}), 400
    face_index = request.form.get("face_index", default=None, type=int)
    strength = float(request.form.get("strength", 0.85))
    blend = request.form.get("blend", "mixed")
    do_color = request.form.get("color_match", "1") != "0"

    sid = uuid.uuid4().hex[:8]
    src = os.path.join("uploads", f"{sid}_src.jpg")
    tgt = os.path.join("uploads", f"{sid}_tgt.jpg")
    out = os.path.join("results", f"{sid}_out.jpg")
    request.files["source"].save(src)
    request.files["target"].save(tgt)

    try:
        swap_faces(
            source_path=src,
            target_path=tgt,
            output_path=out,
            face_index=face_index,
            do_color_match=do_color,
            strength=strength,
            blend_mode=blend,
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return send_file(out, mimetype="image/jpeg")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
