import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "heart_disease_model.json"


def sigmoid(value):
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def predict(values):
    model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    standardized = [
        (float(value) - mean) / scale
        for value, mean, scale in zip(
            values,
            model["means"],
            model["scales"],
        )
    ]
    logit = model["bias"] + sum(
        weight * value
        for weight, value in zip(model["weights"], standardized)
    )
    probability = sigmoid(logit)
    return {
        "probability": probability,
        "percentage": round(probability * 100, 1),
        "prediction": "Heart disease likely" if probability >= model["threshold"] else "Heart disease unlikely",
        "threshold": model["threshold"],
    }


PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Heart Disease Risk Predictor</title>
  <style>
    :root { --navy:#17243a; --blue:#1f67d1; --pale:#eef5ff; --red:#c83d50; --green:#24865d; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:Segoe UI,Arial,sans-serif; background:#f4f7fb; color:#1d2939; }
    header { background:linear-gradient(135deg,#17243a,#24486f); color:white; padding:28px 5vw; }
    header h1 { margin:0 0 6px; font-size:28px; }
    header p { margin:0; opacity:.8; }
    main { max-width:1100px; margin:28px auto; padding:0 20px; display:grid; grid-template-columns:1.6fr .8fr; gap:22px; }
    .card { background:white; border-radius:14px; box-shadow:0 8px 24px rgba(23,36,58,.09); padding:24px; }
    .grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }
    label { display:block; font-weight:650; font-size:13px; margin-bottom:7px; }
    input, select { width:100%; height:43px; border:1px solid #ccd5e0; border-radius:8px; padding:10px 12px; font-size:15px; background:white; }
    input:focus, select:focus { outline:none; border-color:var(--blue); box-shadow:0 0 0 3px rgba(31,103,209,.12); }
    button { width:100%; height:48px; border:none; border-radius:8px; background:var(--blue); color:white; font-weight700; font-size15px; cursor:pointer; margin-top:20px; }
    button:hover { background:#1859b3; }
    .result { text-align:center; padding:18px 10px; }
    .score { font-size:48px; font-weight800; margin:10px 0 4px; }
    .badge { display:inline-block; border-radius:20px; padding:8px 14px; font-weight:700; background:var(--pale); color:var(--blue); }
    .badge.high { background:#fdecef; color:var(--red); }
    .badge.low { background:#eaf7f1; color:var(--green); }
    .note { margin-top:18px; font-size:12px; line-height:1.5; color:#667085; }
    .metrics { margin-top:16px; border-top:1px solid #edf0f4; padding-top:14px; font-size13px; line-height1.8; }
    @media (max-width:800px) { main { grid-template-columns:1fr; } .grid { grid-template-columns:1fr; } }
  </style>
</head>
<body>
  <header>
    <h1>Heart Disease Risk Predictor</h1>
    <p>Enter patient information to calculate a model-based probability.</p>
  </header>
  <main>
    <section class="card">
      <form id="prediction-form">
        <div class="grid">
          <div><label for="age">Age</label><input id="age" type="number" min="1" max="120" value="55" required></div>
          <div><label for="sex">Sex</label><select id="sex"><option>Male</option><option>Female</option></select></div>
          <div><label for="blood_pressure">Blood pressure</label><input id="blood_pressure" type="number" min="50" max="250" value="130" required></div>
          <div><label for="cholesterol">Cholesterol</label><input id="cholesterol" type="number" min="50" max="500" value="220" required></div>
          <div><label for="bmi">BMI</label><input id="bmi" type="number" min="10" max="70" step="0.1" value="28" required></div>
          <div><label for="smoker">Smoker</label><select id="smoker"><option>No</option><option>Yes</option></select></div>
          <div><label for="diabetes">Diabetes</label><select id="diabetes"><option>No</option><option>Yes</option></select></div>
          <div><label for="physical_activity">Physical activity (0–4)</label><input id="physical_activity" type="number" min="0" max="4" value="2" required></div>
          <div><label for="family_history">Family history</label><select id="family_history"><option>No</option><option>Yes</option></select></div>
          <div><label for="stress_level">Stress level (1–10)</label><input id="stress_level" type="number" min="1" max="10" value="5" required></div>
        </div>
        <button type="submit">Calculate risk</button>
      </form>
    </section>
    <aside class="card">
      <div class="result">
        <div style="font-weight:700">Predicted risk</div>
        <div id="score" class="score">—</div>
        <div id="badge" class="badge">Awaiting input</div>
      </div>
      <div class="metrics">
        <strong>Model performance</strong><br>
        Accuracy: 54.0%<br>
        Recall: 66.0%<br>
        ROC AUC: 0.518
      </div>
      <div class="note">
        This tool is for educational use with synthetic data and is not a medical diagnosis.
      </div>
    </aside>
  </main>
  <script>
    const form = document.getElementById("prediction-form");
    form.addEventListener("submit", async (event) => {
      event.preventEventDefault?.();
      event.preventDefault();
      const get = id => document.getElementById(id).value;
      const values = [
        Number(get("age")),
        get("sex") === "Male" ? 1 : 0,
        Number(get("blood_pressure")),
        Number(get("cholesterol")),
        Number(get("bmi")),
        get("smoker") === "Yes" ? 1 : 0,
        get("diabetes") === "Yes" ? 1 : 0,
        Number(get("physical_activity")),
        get("family_history") === "Yes" ? 1 : 0,
        Number(get("stress_level"))
      ];
      const response = await fetch("/predict", {
        method:"POST",
        headers:{ "Content-Type":"application/json" },
        body:JSON.stringify({ values })
      });
      const result = await response.json();
      document.getElementById("score").textContent = result.percentage + "%";
      const badge = document.getElementById("badge");
      badge.textContent = result.prediction;
      badge.className = "badge " + (result.percentage >= 50 ? "high" : "low");
    });
  </script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if unquote(self.path).split("?", 1)[0] == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        if unquote(self.path).split("?", 1)[0] != "/predict":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            values = payload["values"]
            if len(values) != 10:
                raise ValueError("Exactly 10 values are required")
            result = predict(values)
            body = json.dumps(result).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as error:
            body = json.dumps({"error": str(error)}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, format, *args):
        print("%s - %s" % (self.address_string(), format % args))


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8080), Handler)
    print("Heart Disease Predictor is running at http://127.0.0.1:8080")
    server.serve_forever()
