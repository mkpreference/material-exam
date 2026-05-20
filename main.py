"""
FastAPI backend for exam document conversion.

POST /upload                — upload separate question + answer doc/docx → Excel
POST /upload-combined       — upload single combined doc/docx → Excel
POST /cancel/{task_id}      — cancel a running conversion
GET  /download-excel/{file_id} — download result.xlsx
GET  /progress/{task_id}    — poll progress (current/total + completed qa_pairs)
GET  /media/{file_id}/{filename} — serve extracted images for preview
GET  /                      — HTML upload page
GET  /health                — health check
"""

import os
import time
import uuid
import traceback
import threading
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse

from converter import convert_to_markdown
from llm_processor import process_exam, process_combined, process_interleaved, CancelledError
from excel_builder import build_excel
import db

_active_tasks: dict[str, dict] = {}
_tasks_lock = threading.Lock()

app = FastAPI(title="材料科学基础考试题目转换系统")
db.init_db()

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
DOCS_DIR = BASE_DIR / "docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(BASE_DIR / "templates", exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)


def _create_session_dir(file_id: str) -> tuple[Path, Path]:
    session_dir = OUTPUT_DIR / file_id
    media_dir = session_dir / "media"
    os.makedirs(session_dir, exist_ok=True)
    os.makedirs(media_dir, exist_ok=True)
    return session_dir, media_dir


def _validate_ext(filename: str | None, label: str) -> str:
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in (".doc", ".docx"):
        raise ValueError(f"{label}文件格式不支持: {ext}，仅支持 .doc 和 .docx")
    return ext


def _save_upload(upload_file: UploadFile, prefix: str) -> tuple[Path, str]:
    ext = os.path.splitext(upload_file.filename or "")[1].lower()
    file_id = uuid.uuid4().hex[:8]
    data = upload_file.file.read()
    path = UPLOAD_DIR / f"{prefix}_{file_id}{ext}"
    path.write_bytes(data)
    # Also save a copy to docs/ with original filename + timestamp
    ts = time.strftime("%Y%m%d_%H%M%S")
    orig_name = os.path.splitext(upload_file.filename or "unknown")[0]
    docs_path = DOCS_DIR / f"{ts}_{prefix}_{orig_name}{ext}"
    docs_path.write_bytes(data)
    return path, file_id


def _is_cancelled(task_id: str) -> bool:
    with _tasks_lock:
        return task_id in _active_tasks and _active_tasks[task_id].get("cancelled", False)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/progress/{task_id}")
async def progress(task_id: str):
    with _tasks_lock:
        task = _active_tasks.get(task_id)
    if not task:
        return {"status": "not_found", "task_id": task_id}
    with _tasks_lock:
        return {
            "status": (
                "done" if task.get("done")
                else ("cancelled" if task.get("cancelled") else "processing")
            ),
            "current": task.get("current", 0),
            "total": task.get("total", 0),
            "qa_pairs": list(task.get("qa_pairs", [])),
            "log": list(task.get("log", [])),
            "result": task.get("result"),
        }


@app.post("/cancel/{task_id}")
async def cancel(task_id: str):
    with _tasks_lock:
        if task_id in _active_tasks:
            _active_tasks[task_id]["cancelled"] = True
            return {"status": "cancelled", "task_id": task_id}
    return {"status": "not_found", "task_id": task_id}


@app.get("/", response_class=HTMLResponse)
async def index():
    template_path = BASE_DIR / "templates" / "upload.html"
    if template_path.exists():
        return HTMLResponse(template_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Upload page not found</h1>", status_code=404)


@app.get("/media/{file_id}/{filename}")
async def serve_media(file_id: str, filename: str):
    path = OUTPUT_DIR / file_id / "media" / filename
    if not path.exists():
        return JSONResponse(status_code=404, content={"error": "File not found"})
    # Serve PNG version for WMF/EMF/GIF (browsers can't render those)
    ext = os.path.splitext(filename)[1].lower()
    if ext in ('.wmf', '.emf'):
        png_name = os.path.splitext(filename)[0] + '.png'
        png_path = OUTPUT_DIR / file_id / "media" / png_name
        if png_path.exists():
            return FileResponse(png_path)
    elif ext == '.gif':
        trimmed_name = os.path.splitext(filename)[0] + '_trim.png'
        trimmed_path = OUTPUT_DIR / file_id / "media" / trimmed_name
        if trimmed_path.exists():
            return FileResponse(trimmed_path)
    return FileResponse(path)


def _init_task(file_id: str, media_dir: str, log_list: list[str]) -> None:
    with _tasks_lock:
        _active_tasks[file_id] = {
            "cancelled": False, "done": False,
            "current": 0, "total": 0,
            "qa_pairs": [],
            "log": log_list, "result": None,
            "media_dir": media_dir,
        }


def _on_result(file_id: str, pair: dict) -> None:
    """Callback: store each completed Q&A pair for real-time preview."""
    with _tasks_lock:
        if file_id in _active_tasks:
            _active_tasks[file_id]["qa_pairs"].append(pair)


def _set_result(file_id: str, success: bool, **kwargs):
    with _tasks_lock:
        if file_id in _active_tasks:
            _active_tasks[file_id]["result"] = {"success": success, "file_id": file_id, **kwargs}


def _mark_done(file_id: str):
    with _tasks_lock:
        if file_id in _active_tasks:
            _active_tasks[file_id]["done"] = True


@app.post("/upload")
async def upload(
    question_file: UploadFile = File(...),
    answer_file: UploadFile = File(...),
    task_id: str = Form(""),
):
    try:
        _validate_ext(question_file.filename, "题目")
        _validate_ext(answer_file.filename, "答案")

        q_path, file_id = _save_upload(question_file, "question")
        a_path, _ = _save_upload(answer_file, "answer")
        if task_id:
            file_id = task_id

        session_dir, media_dir = _create_session_dir(file_id)
        log_list: list[str] = []
        _init_task(file_id, str(media_dir), log_list)

        def _run():
            db.create_session(file_id, question_file.filename or "", answer_file.filename or "")
            try:
                log_list.append("开始转换文档为 Markdown...")
                question_md = convert_to_markdown(str(q_path), media_dir=str(media_dir))
                answer_md = convert_to_markdown(str(a_path), media_dir=str(media_dir))
                log_list.append(f"题目文档: {len(question_md)} 字符，答案文档: {len(answer_md)} 字符")

                cancel_fn = lambda: _is_cancelled(file_id)

                def on_progress(current: int, total: int):
                    with _tasks_lock:
                        if file_id in _active_tasks:
                            _active_tasks[file_id]["current"] = current
                            _active_tasks[file_id]["total"] = total

                qa_pairs, _ = process_exam(
                    question_md, answer_md,
                    cancel_check=cancel_fn, log=log_list,
                    progress_callback=on_progress,
                    result_callback=lambda p: _on_result(file_id, p),
                )

                log_list.append("正在生成 Excel...")
                xlsx_path = session_dir / "result.xlsx"
                build_excel(qa_pairs, str(media_dir), str(xlsx_path))
                log_list.append(f"Excel 已保存: {xlsx_path}")

                log_list.append("正在保存到数据库...")
                db.update_session_status(file_id, 'completed', len(qa_pairs))
                db.insert_qa_pairs(file_id, qa_pairs)
                log_list.append(f"已保存 {len(qa_pairs)} 道题到数据库")

                _set_result(file_id, True, total_questions=len(qa_pairs))
            except CancelledError:
                db.update_session_status(file_id, 'cancelled')
                _set_result(file_id, False, error="用户取消转换")
            except Exception as e:
                traceback.print_exc()
                db.update_session_status(file_id, 'failed', error_message=str(e))
                _set_result(file_id, False, error=f"转换失败: {str(e)}")
            finally:
                _mark_done(file_id)

        threading.Thread(target=_run, daemon=True).start()
        return {"status": "processing", "task_id": file_id}

    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/upload-combined")
async def upload_combined(
    combined_file: UploadFile = File(...),
    task_id: str = Form(""),
):
    try:
        _validate_ext(combined_file.filename, "文档")
        path, file_id = _save_upload(combined_file, "combined")
        if task_id:
            file_id = task_id

        session_dir, media_dir = _create_session_dir(file_id)
        log_list: list[str] = []
        _init_task(file_id, str(media_dir), log_list)

        def _run():
            db.create_session(file_id, combined_file.filename or "", "", "combined")
            try:
                log_list.append("开始转换文档为 Markdown...")
                full_md = convert_to_markdown(str(path), media_dir=str(media_dir))
                log_list.append(f"文档: {len(full_md)} 字符")

                cancel_fn = lambda: _is_cancelled(file_id)

                def on_progress(current: int, total: int):
                    with _tasks_lock:
                        if file_id in _active_tasks:
                            _active_tasks[file_id]["current"] = current
                            _active_tasks[file_id]["total"] = total

                qa_pairs, _ = process_combined(
                    full_md,
                    cancel_check=cancel_fn, log=log_list,
                    progress_callback=on_progress,
                    result_callback=lambda p: _on_result(file_id, p),
                )

                log_list.append("正在生成 Excel...")
                xlsx_path = session_dir / "result.xlsx"
                build_excel(qa_pairs, str(media_dir), str(xlsx_path))
                log_list.append(f"Excel 已保存: {xlsx_path}")

                log_list.append("正在保存到数据库...")
                db.update_session_status(file_id, 'completed', len(qa_pairs))
                db.insert_qa_pairs(file_id, qa_pairs)
                log_list.append(f"已保存 {len(qa_pairs)} 道题到数据库")

                _set_result(file_id, True, total_questions=len(qa_pairs))
            except CancelledError:
                db.update_session_status(file_id, 'cancelled')
                _set_result(file_id, False, error="用户取消转换")
            except Exception as e:
                traceback.print_exc()
                db.update_session_status(file_id, 'failed', error_message=str(e))
                _set_result(file_id, False, error=f"转换失败: {str(e)}")
            finally:
                _mark_done(file_id)

        threading.Thread(target=_run, daemon=True).start()
        return {"status": "processing", "task_id": file_id}

    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/upload-interleaved")
async def upload_interleaved(
    combined_file: UploadFile = File(...),
    task_id: str = Form(""),
):
    """Upload a single .doc/.docx where each question is immediately followed by its answer."""
    try:
        _validate_ext(combined_file.filename, "文档")
        path, file_id = _save_upload(combined_file, "interleaved")
        if task_id:
            file_id = task_id

        session_dir, media_dir = _create_session_dir(file_id)
        log_list: list[str] = []
        _init_task(file_id, str(media_dir), log_list)

        def _run():
            db.create_session(file_id, combined_file.filename or "", "", "interleaved")
            try:
                log_list.append("开始转换文档为 Markdown...")
                full_md = convert_to_markdown(str(path), media_dir=str(media_dir))
                log_list.append(f"文档: {len(full_md)} 字符")

                cancel_fn = lambda: _is_cancelled(file_id)

                def on_progress(current: int, total: int):
                    with _tasks_lock:
                        if file_id in _active_tasks:
                            _active_tasks[file_id]["current"] = current
                            _active_tasks[file_id]["total"] = total

                qa_pairs, _ = process_interleaved(
                    full_md,
                    cancel_check=cancel_fn, log=log_list,
                    progress_callback=on_progress,
                    result_callback=lambda p: _on_result(file_id, p),
                )

                log_list.append("正在生成 Excel...")
                xlsx_path = session_dir / "result.xlsx"
                build_excel(qa_pairs, str(media_dir), str(xlsx_path))
                log_list.append(f"Excel 已保存: {xlsx_path}")

                log_list.append("正在保存到数据库...")
                db.update_session_status(file_id, 'completed', len(qa_pairs))
                db.insert_qa_pairs(file_id, qa_pairs)
                log_list.append(f"已保存 {len(qa_pairs)} 道题到数据库")

                _set_result(file_id, True, total_questions=len(qa_pairs))
            except CancelledError:
                db.update_session_status(file_id, 'cancelled')
                _set_result(file_id, False, error="用户取消转换")
            except Exception as e:
                traceback.print_exc()
                db.update_session_status(file_id, 'failed', error_message=str(e))
                _set_result(file_id, False, error=f"转换失败: {str(e)}")
            finally:
                _mark_done(file_id)

        threading.Thread(target=_run, daemon=True).start()
        return {"status": "processing", "task_id": file_id}

    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/download-excel/{file_id}")
async def download_excel(file_id: str):
    xlsx_path = OUTPUT_DIR / file_id / "result.xlsx"
    if not xlsx_path.exists():
        return JSONResponse(status_code=404, content={"error": "File not found"})
    return FileResponse(
        xlsx_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename=exam_result_{file_id}.xlsx"},
    )


@app.get("/exams", response_class=HTMLResponse)
async def database_page():
    template_path = BASE_DIR / "templates" / "database.html"
    if template_path.exists():
        return HTMLResponse(template_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Page not found</h1>", status_code=404)


@app.get("/api/sessions")
async def list_sessions():
    sessions = db.get_all_sessions()
    return {"sessions": sessions}


@app.get("/api/sessions/{session_id}")
async def get_session_detail(session_id: str):
    session = db.get_session(session_id)
    if not session:
        return JSONResponse(status_code=404, content={"error": "Session not found"})
    qa_pairs = db.get_qa_pairs(session_id)
    return {"session": session, "qa_pairs": qa_pairs}


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str):
    db.delete_session(session_id)
    return {"status": "deleted"}


@app.put("/api/sessions/{session_id}/rename")
async def rename_session(session_id: str, body: dict):
    """Rename a session."""
    name = body.get("name", "")
    db.rename_session(session_id, name)
    return {"status": "renamed", "name": name}


@app.post("/api/sessions/{session_id}/pairs/insert")
async def insert_qa_pair(session_id: str, body: dict):
    """Insert a new Q&A pair at a specific 0-based position (defaults to end)."""
    display_order = body.get("display_order")
    if display_order is None:
        # Insert at end
        existing = db.get_qa_pairs(session_id)
        display_order = len(existing)
    db.insert_qa_pair(
        session_id,
        display_order,
        question=body.get("question", ""),
        answer=body.get("answer", ""),
        options=body.get("options", ""),
        question_id=body.get("question_id", ""),
    )
    return {"status": "inserted", "display_order": display_order}


@app.put("/api/sessions/{session_id}/pairs/{display_order}")
async def update_qa_pair(session_id: str, display_order: int, body: dict):
    """Update a single Q&A pair's question, options, answer, or question_id."""
    db.update_qa_pair(
        session_id, display_order,
        question=body.get("question"),
        options=body.get("options"),
        answer=body.get("answer"),
        question_id=body.get("question_id"),
    )
    return {"status": "updated"}


@app.get("/download-excel-db/{session_id}")
async def download_excel_db(session_id: str):
    qa_pairs = db.get_qa_pairs(session_id)
    if not qa_pairs:
        return JSONResponse(status_code=404, content={"error": "No questions found"})
    media_dir = OUTPUT_DIR / session_id / "media"
    xlsx_path = OUTPUT_DIR / session_id / "result.xlsx"
    if not xlsx_path.exists():
        build_excel(qa_pairs, str(media_dir), str(xlsx_path))
    return FileResponse(
        xlsx_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename=exam_result_{session_id}.xlsx"},
    )


@app.get("/export-db")
async def export_database():
    """Export the entire SQLite database file."""
    if not os.path.exists(db.DB_PATH):
        return JSONResponse(status_code=404, content={"error": "Database file not found"})
    return FileResponse(
        db.DB_PATH,
        media_type="application/octet-stream",
        headers={"Content-Disposition": "attachment; filename=exam_data.db"},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
