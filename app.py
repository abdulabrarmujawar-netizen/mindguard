"""MindGuard — Teen Mental Health Risk Detection Web Application.

IMPORTANT: MindGuard is an educational ML screening tool, NOT a medical diagnosis.
"""

from __future__ import annotations

import csv
import io
import sqlite3
from functools import wraps
from typing import Any, Callable

from flask import (
    Flask,
    Response,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from flask_wtf.csrf import CSRFError, CSRFProtect
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from config import (
    ALLOWED_VALUES,
    Config,
    FEATURE_COLUMNS,
    NUMERIC_BOUNDS,
    RISK_LABELS,
    SAMPLE_CSV_PATH,
)
from db import (
    close_db,
    create_upload_batch,
    create_user,
    delete_assessment_for_user,
    delete_batch_for_user,
    get_assessment_for_user,
    get_batch_for_user,
    get_user_by_email,
    get_user_by_id,
    get_user_history,
    init_db,
    save_assessment_with_predictions,
)
from predictor import model_service
from recommendations import COUNSELING_GUIDE, HELPLINE_INFO, highest_flagged_level
from validation import (
    FRIENDLY_LABELS,
    parse_and_validate_csv,
    validate_assessment_record,
    validate_login,
    validate_registration,
)

csrf = CSRFProtect()


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Application factory for MindGuard."""
    app = Flask(__name__)
    app.config.from_object(Config)

    if test_config:
        app.config.update(test_config)

    csrf.init_app(app)
    app.teardown_appcontext(close_db)

    with app.app_context():
        init_db()
        try:
            model_service.load()
        except FileNotFoundError as exc:
            app.logger.warning("ML artifacts not loaded yet: %s", exc)

    # ---- Request lifecycle & global template context ----

    @app.before_request
    def load_logged_in_user() -> None:
        user_id = session.get("user_id")
        if user_id is None:
            g.user = None
        else:
            user = get_user_by_id(int(user_id))
            if user is None:
                session.clear()
                g.user = None
            else:
                g.user = dict(user)

    @app.after_request
    def add_security_headers(response: Response) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        metrics = model_service.metrics if model_service._loaded else {}
        dataset_info = metrics.get("dataset", {}) if metrics else {}
        return {
            "current_user": getattr(g, "user", None),
            "helpline": HELPLINE_INFO,
            "dataset_is_synthetic": dataset_info.get("is_synthetic", True),
            "dataset_source_label": dataset_info.get(
                "source_label", "SYNTHETIC DEMO DATASET (No real dataset attached)"
            ),
            "risk_labels": RISK_LABELS,
        }

    def login_required(view: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(view)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if g.user is None:
                flash("Please log in to access that page.", "info")
                return redirect(url_for("login", next=request.path))
            return view(*args, **kwargs)

        return wrapped

    def _safe_next_url(candidate: str | None) -> str:
        """Allow only local relative redirects to prevent open-redirect bugs."""
        if candidate and candidate.startswith("/") and not candidate.startswith("//"):
            return candidate
        return url_for("assess")

    # ---- Error Handlers ----

    @app.errorhandler(CSRFError)
    def handle_csrf_error(exc: CSRFError) -> tuple[str, int]:
        flash("Your security token expired or was invalid. Please try submitting again.", "error")
        return render_template("error.html", code=400, title="Security Check Failed", message=exc.description), 400

    @app.errorhandler(404)
    def handle_404(_exc: Exception) -> tuple[str, int]:
        return render_template(
            "error.html",
            code=404,
            title="Page Not Found",
            message="The page or record you requested could not be found.",
        ), 404

    @app.errorhandler(413)
    def handle_413(_exc: Exception) -> tuple[str, int]:
        flash("File is too large. Maximum allowed CSV upload size is 2 MB.", "error")
        return redirect(url_for("assess", tab="csv"))

    @app.errorhandler(500)
    def handle_500(_exc: Exception) -> tuple[str, int]:
        return render_template(
            "error.html",
            code=500,
            title="Something Went Wrong",
            message="An unexpected server error occurred. Please try again.",
        ), 500

    # ---- Public Routes ----

    @app.route("/")
    def index() -> str:
        metrics = model_service.metrics if model_service._loaded else {}
        return render_template(
            "index.html",
            metrics=metrics,
            model_count=len(metrics.get("models", [])) or 6,
            feature_count=len(FEATURE_COLUMNS),
        )

    @app.route("/dashboard")
    def dashboard() -> str:
        metrics = model_service.metrics if model_service._loaded else {}
        return render_template("dashboard.html", metrics=metrics)

    @app.route("/api/metrics")
    def api_metrics() -> Response:
        metrics = model_service.metrics if model_service._loaded else {}
        return jsonify(metrics)

    @app.route("/download/sample-csv")
    def download_sample_csv() -> Response:
        if not SAMPLE_CSV_PATH.exists():
            abort(404)
        return send_file(
            SAMPLE_CSV_PATH,
            as_attachment=True,
            download_name="mindguard_sample_upload.csv",
            mimetype="text/csv",
        )

    # ---- Authentication Routes ----

    @app.route("/register", methods=["GET", "POST"])
    def register() -> str | Response:
        if g.user is not None:
            return redirect(url_for("assess"))

        form_data = {"full_name": "", "email": ""}
        errors: dict[str, str] = {}

        if request.method == "POST":
            full_name = request.form.get("full_name", "")
            email = request.form.get("email", "")
            password = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")

            form_data = {"full_name": full_name.strip(), "email": email.strip().lower()}
            errors = validate_registration(full_name, email, password, confirm_password)

            if not errors:
                existing = get_user_by_email(email)
                if existing is not None:
                    errors["email"] = "An account with this email already exists. Please log in instead."
                else:
                    password_hash = generate_password_hash(password)
                    try:
                        user_id = create_user(full_name, email, password_hash)
                    except sqlite3.IntegrityError:
                        errors["email"] = "An account with this email already exists."
                    else:
                        session.clear()
                        session["user_id"] = user_id
                        flash("Account created successfully! Welcome to MindGuard.", "success")
                        return redirect(url_for("assess"))

        return render_template("register.html", form_data=form_data, errors=errors)

    @app.route("/login", methods=["GET", "POST"])
    def login() -> str | Response:
        if g.user is not None:
            return redirect(url_for("assess"))

        form_data = {"email": ""}
        errors: dict[str, str] = {}
        next_url = request.args.get("next") or request.form.get("next") or ""

        if request.method == "POST":
            email = request.form.get("email", "")
            password = request.form.get("password", "")
            form_data = {"email": email.strip().lower()}
            errors = validate_login(email, password)

            if not errors:
                user = get_user_by_email(email)
                if user is None or not check_password_hash(user["password_hash"], password):
                    errors["general"] = "Invalid email or password. Please check your credentials and try again."
                else:
                    session.clear()
                    session["user_id"] = int(user["id"])
                    flash(f"Welcome back, {user['full_name']}!", "success")
                    return redirect(_safe_next_url(next_url))

        return render_template("login.html", form_data=form_data, errors=errors, next_url=next_url)

    @app.route("/logout", methods=["POST"])
    def logout() -> Response:
        session.clear()
        flash("You have been safely logged out.", "info")
        return redirect(url_for("index"))

    # ---- Assessment & CSV Upload Routes ----

    @app.route("/assess", methods=["GET", "POST"])
    @login_required
    def assess() -> str | Response:
        active_tab = request.args.get("tab", "individual")
        if active_tab not in ("individual", "csv"):
            active_tab = "individual"

        form_data: dict[str, str] = {}
        errors: dict[str, str] = {}
        csv_errors: list[str] = []

        if request.method == "POST":
            submission_type = request.form.get("submission_type", "individual")

            if submission_type == "individual":
                active_tab = "individual"
                raw_input = {col: request.form.get(col, "") for col in FEATURE_COLUMNS}
                form_data = {k: v.strip() for k, v in raw_input.items()}
                cleaned, errors = validate_assessment_record(raw_input)

                if not errors and cleaned is not None:
                    try:
                        predictions = model_service.predict_all_separately(cleaned)
                    except FileNotFoundError as exc:
                        flash(str(exc), "error")
                    else:
                        assessment_id = save_assessment_with_predictions(
                            user_id=int(g.user["id"]),
                            cleaned_input=cleaned,
                            predictions=predictions,
                            source_type="individual",
                        )
                        flash("Assessment saved. Review each model's separate prediction below.", "success")
                        return redirect(url_for("view_result", assessment_id=assessment_id))

            elif submission_type == "csv":
                active_tab = "csv"
                uploaded = request.files.get("csv_file")
                if uploaded is None or not uploaded.filename:
                    csv_errors.append("Please choose a CSV file before uploading.")
                else:
                    safe_name = secure_filename(uploaded.filename) or "uploaded.csv"
                    if not safe_name.lower().endswith(".csv"):
                        csv_errors.append("Only .csv files are accepted.")
                    else:
                        raw_bytes = uploaded.read()
                        valid_rows, parse_errors = parse_and_validate_csv(
                            raw_bytes, max_rows=int(app.config["MAX_CSV_ROWS"])
                        )
                        if parse_errors:
                            csv_errors.extend(parse_errors)
                        elif not valid_rows:
                            csv_errors.append("No valid rows found in the uploaded CSV file.")
                        else:
                            try:
                                model_service.ensure_loaded()
                                batch_id = create_upload_batch(
                                    user_id=int(g.user["id"]),
                                    filename=safe_name,
                                    total_rows=len(valid_rows),
                                    valid_rows=len(valid_rows),
                                )
                                for entry in valid_rows:
                                    preds = model_service.predict_all_separately(entry["data"])
                                    save_assessment_with_predictions(
                                        user_id=int(g.user["id"]),
                                        cleaned_input=entry["data"],
                                        predictions=preds,
                                        source_type="csv",
                                        batch_id=batch_id,
                                        row_number=int(entry["row_number"]),
                                    )
                            except FileNotFoundError as exc:
                                csv_errors.append(str(exc))
                            else:
                                flash(
                                    f"Processed {len(valid_rows)} row(s) from '{safe_name}'. Each model's results are saved separately.",
                                    "success",
                                )
                                return redirect(url_for("view_batch", batch_id=batch_id))

        return render_template(
            "assess.html",
            active_tab=active_tab,
            form_data=form_data,
            errors=errors,
            csv_errors=csv_errors,
            allowed_values=ALLOWED_VALUES,
            numeric_bounds=NUMERIC_BOUNDS,
            friendly_labels=FRIENDLY_LABELS,
            max_csv_rows=int(app.config["MAX_CSV_ROWS"]),
        )

    @app.route("/result/<int:assessment_id>")
    @login_required
    def view_result(assessment_id: int) -> str:
        assessment = get_assessment_for_user(assessment_id, int(g.user["id"]))
        if assessment is None:
            abort(404)

        caution_level = highest_flagged_level(assessment["predictions"])
        flagged_levels = sorted(
            {p["predicted_label"] for p in assessment["predictions"]},
            key=lambda lbl: RISK_LABELS.index(lbl),
        )
        return render_template(
            "result.html",
            assessment=assessment,
            caution_level=caution_level,
            flagged_levels=flagged_levels,
            counseling_guide=COUNSELING_GUIDE,
            friendly_labels=FRIENDLY_LABELS,
            feature_columns=FEATURE_COLUMNS,
        )

    @app.route("/batch/<int:batch_id>")
    @login_required
    def view_batch(batch_id: int) -> str:
        batch = get_batch_for_user(batch_id, int(g.user["id"]))
        if batch is None:
            abort(404)

        # Build per-model counts (keeping each model strictly separate!)
        model_distributions: dict[str, dict[str, Any]] = {}
        for item in batch["assessments"]:
            for pred in item["predictions"]:
                key = pred["model_key"]
                if key not in model_distributions:
                    model_distributions[key] = {
                        "model_name": pred["model_name"],
                        "Low": 0,
                        "Medium": 0,
                        "High": 0,
                    }
                model_distributions[key][pred["predicted_label"]] += 1

        any_high = any(
            pred["predicted_label"] == "High"
            for item in batch["assessments"]
            for pred in item["predictions"]
        )
        any_medium = any(
            pred["predicted_label"] == "Medium"
            for item in batch["assessments"]
            for pred in item["predictions"]
        )
        caution_level = "High" if any_high else ("Medium" if any_medium else "Low")

        return render_template(
            "batch_result.html",
            batch=batch,
            model_distributions=list(model_distributions.values()),
            caution_level=caution_level,
            counseling_guide=COUNSELING_GUIDE,
        )

    @app.route("/batch/<int:batch_id>/export")
    @login_required
    def export_batch_csv(batch_id: int) -> Response:
        batch = get_batch_for_user(batch_id, int(g.user["id"]))
        if batch is None:
            abort(404)

        output = io.StringIO()
        writer = csv.writer(output)

        model_keys: list[str] = []
        header = ["row_number"] + FEATURE_COLUMNS
        if batch["assessments"]:
            for p in batch["assessments"][0]["predictions"]:
                model_keys.append(p["model_key"])
                header.extend([f"{p['model_key']}_prediction", f"{p['model_key']}_confidence_pct"])
        writer.writerow(header)

        for item in batch["assessments"]:
            row = [item["row_number"]] + [item[col] for col in FEATURE_COLUMNS]
            pred_map = {p["model_key"]: p for p in item["predictions"]}
            for key in model_keys:
                pred = pred_map.get(key)
                if pred:
                    row.extend([pred["predicted_label"], f"{pred['confidence'] * 100:.2f}"])
                else:
                    row.extend(["", ""])
            writer.writerow(row)

        csv_text = output.getvalue()
        filename = f"mindguard_batch_{batch_id}_results.csv"
        return Response(
            csv_text,
            mimetype="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.route("/history")
    @login_required
    def history() -> str:
        user_history = get_user_history(int(g.user["id"]))
        return render_template("history.html", history=user_history)

    @app.route("/history/assessment/<int:assessment_id>/delete", methods=["POST"])
    @login_required
    def delete_assessment(assessment_id: int) -> Response:
        if delete_assessment_for_user(assessment_id, int(g.user["id"])):
            flash("Assessment record deleted.", "info")
        else:
            flash("Record not found or you do not have permission to delete it.", "error")
        return redirect(url_for("history"))

    @app.route("/history/batch/<int:batch_id>/delete", methods=["POST"])
    @login_required
    def delete_batch(batch_id: int) -> Response:
        if delete_batch_for_user(batch_id, int(g.user["id"])):
            flash("CSV batch record deleted.", "info")
        else:
            flash("Batch not found or you do not have permission to delete it.", "error")
        return redirect(url_for("history"))

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
