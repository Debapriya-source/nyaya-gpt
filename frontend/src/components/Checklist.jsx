"use client";
import { useState } from "react";
import {
  MAX_STEPS,
  addStep,
  editStep,
  removeStep,
  toggleStep,
  normalizeStep,
} from "../lib/prepare.mjs";

export default function Checklist({ record, update }) {
  const [editing, setEditing] = useState(null);
  const [draft, setDraft] = useState("");
  const [adding, setAdding] = useState("");
  const [error, setError] = useState("");

  function saveEdit(e) {
    e.preventDefault();
    const text = draft.replace(/\s+/g, " ").trim();
    if (!text) return setError("Write a step or cancel the edit.");
    if (
      record.steps.some(
        (s) => s !== editing && normalizeStep(s) === normalizeStep(text),
      )
    )
      return setError("That step is already on the checklist.");
    update((r) => {
      const i = r.steps.indexOf(editing);
      return i < 0 ? r : editStep(r, i, text);
    });
    setEditing(null);
    setError("");
  }

  function saveAdd(e) {
    e.preventDefault();
    const text = adding.replace(/\s+/g, " ").trim();
    if (!text) return;
    if (record.steps.some((s) => normalizeStep(s) === normalizeStep(text)))
      return setError("That step is already on the checklist.");
    update((r) => addStep(r, text));
    setAdding("");
    setError("");
  }

  return (
    <div className="checklist">
      {record.steps.map((s, i) =>
        editing === s ? (
          <form className="taskEdit" key={i + ":" + s} onSubmit={saveEdit}>
            <input
              aria-label="Edit checklist step"
              value={draft}
              maxLength={200}
              autoFocus
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Escape") {
                  setEditing(null);
                  setError("");
                }
              }}
            />
            <div className="taskActions">
              <button type="submit" className="link">Save</button>
              <button
                type="button"
                className="link"
                onClick={() => {
                  setEditing(null);
                  setError("");
                }}
              >
                Cancel
              </button>
            </div>
          </form>
        ) : (
          <div className="taskRow" key={i + ":" + s}>
            <label className="task">
              <input
                type="checkbox"
                checked={Boolean(record.checks[i])}
                onChange={() =>
                  update((r) => {
                    const at = r.steps.indexOf(s);
                    return at < 0 ? r : toggleStep(r, at);
                  })
                }
              />
              <span>{s}</span>
            </label>
            <div className="taskActions">
              <button
                type="button"
                className="link"
                aria-label={"Edit step: " + s}
                onClick={() => {
                  setEditing(s);
                  setDraft(s);
                  setError("");
                }}
              >
                Edit
              </button>
              <button
                type="button"
                className="link"
                aria-label={"Remove step: " + s}
                onClick={() =>
                  update((r) => {
                    const at = r.steps.indexOf(s);
                    return at < 0 ? r : removeStep(r, at);
                  })
                }
              >
                Remove
              </button>
            </div>
          </div>
        ),
      )}
      {record.steps.length < MAX_STEPS && (
        <form className="taskAdd" onSubmit={saveAdd}>
          <input
            aria-label="New checklist step"
            placeholder="Add your own step"
            value={adding}
            maxLength={200}
            onChange={(e) => setAdding(e.target.value)}
          />
          <button type="submit" className="outline" disabled={!adding.trim()}>
            Add
          </button>
        </form>
      )}
      {error && <small role="alert">{error}</small>}
    </div>
  );
}
