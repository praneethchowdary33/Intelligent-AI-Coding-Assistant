const codeEditor = document.getElementById("codeEditor");
const analyzeButton = document.getElementById("analyzeButton");
const resultsPanel = document.getElementById("resultsPanel");

function showToast(message, type = "success") {
  const container = document.getElementById("toastContainer");
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  toast.textContent = message;
  container.appendChild(toast);
  setTimeout(() => toast.remove(), 4000);
}

function showAnalysisStatus(message, type) {
  const status = document.getElementById("analysisStatus");
  if (!status) return;
  status.textContent = message;
  status.className = `analysis-status ${type}`;
  status.hidden = !message;
}

async function readAnalysisResponse(response, onProgress) {
  const contentType = response.headers.get("content-type") || "";
  if (!contentType.includes("text/event-stream")) {
    const data = await response.json().catch(() => null);
    if (!response.ok) {
      throw new Error(data?.error || `Analysis failed (HTTP ${response.status}).`);
    }
    if (!data) throw new Error("The server returned an invalid analysis response.");
    return data;
  }
  if (!response.ok) {
    throw new Error(`Analysis failed (HTTP ${response.status}).`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let result = null;
  const handleFrame = (frame) => {
    let eventName = "message";
    const dataLines = [];
    for (const line of frame.split(/\r?\n/)) {
      if (line.startsWith("event:")) eventName = line.slice(6).trim();
      if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
    }
    if (!dataLines.length) return;
    const payload = JSON.parse(dataLines.join("\n"));
    if (eventName === "progress") onProgress(payload.message);
    if (eventName === "error") {
      const stage = payload.stage ? ` (${payload.stage})` : "";
      throw new Error(`${payload.error || "Analysis failed."}${stage}`);
    }
    if (eventName === "result") result = payload;
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop() || "";
      frames.forEach(handleFrame);
      if (done) break;
    }
    if (buffer.trim()) handleFrame(buffer);
  } finally {
    reader.releaseLock();
  }
  if (!result) throw new Error("The analysis stream ended without a result.");
  return result;
}

function escapeHtml(value) {
  const div = document.createElement("div");
  div.textContent = value == null ? "" : String(value);
  return div.innerHTML;
}

const modeNames = ["generate", "debug", "explain"];
function selectMode(mode, updateHash = true) {
  if (!modeNames.includes(mode)) mode = "debug";
  modeNames.forEach((name) => {
    const panel = document.getElementById(`${name}Mode`);
    const tab = document.querySelector(`[data-mode-tab="${name}"]`);
    if (panel) panel.hidden = name !== mode;
    if (tab) {
      tab.classList.toggle("active", name === mode);
      tab.setAttribute("aria-selected", String(name === mode));
    }
  });
  if (updateHash) history.replaceState(null, "", `#${mode}`);
}

document.querySelectorAll("[data-mode-tab]").forEach((tab) => {
  tab.addEventListener("click", () => selectMode(tab.dataset.modeTab));
});
document.querySelectorAll("[data-mode-link]").forEach((link) => {
  link.addEventListener("click", (event) => {
    if (location.pathname === "/dashboard" || location.pathname === "/") {
      event.preventDefault();
      selectMode(link.dataset.modeLink);
    }
  });
});
if (document.getElementById("debugMode")) {
  selectMode(location.hash.slice(1), false);
}

function setLoading(button, loading, label) {
  if (!button) return;
  button.disabled = loading;
  button.classList.toggle("loading", loading);
  const buttonLabel = button.querySelector(".button-label");
  if (buttonLabel) buttonLabel.textContent = label;
}

async function postAssistantRequest(url, payload) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 100000);
  try {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    const data = await response.json().catch(() => null);
    if (!response.ok) {
      const stage = data && data.stage ? ` (${data.stage})` : "";
      throw new Error(`${data?.error || `Request failed (HTTP ${response.status}).`}${stage}`);
    }
    if (!data) throw new Error("The server returned an invalid response.");
    return data;
  } catch (error) {
    if (error && error.name === "AbortError") {
      throw new Error("The request timed out. Please try again.");
    }
    if (error instanceof TypeError) {
      throw new Error("Unable to reach the server. Check your connection and try again.");
    }
    throw error;
  } finally {
    clearTimeout(timeoutId);
  }
}

function highlightCode(element, source, language) {
  if (!element) return;
  const languageClass = {
    "C++": "cpp",
    "C#": "csharp",
    Bash: "bash",
    SQL: "sql",
  }[language] || (language || "plaintext").toLowerCase();
  element.textContent = source || "";
  element.className = `language-${languageClass}`;
  if (window.hljs) window.hljs.highlightElement(element);
}

function renderLineExplanations(element, entries) {
  if (!element) return;
  element.innerHTML = (Array.isArray(entries) ? entries : []).map((entry) => {
    const line = entry.line_number == null ? "" : `Line ${entry.line_number}`;
    return `<li><code>${escapeHtml(line)}</code><span>${escapeHtml(entry.explanation || "")}</span></li>`;
  }).join("") || '<li class="assistant-source-empty">No line-by-line explanation was returned.</li>';
}

function renderSources(element, sources, emptyMessage) {
  if (!element) return;
  element.innerHTML = (Array.isArray(sources) ? sources : []).map((source) => `
    <div class="source-item">
      <div class="source-meta">
        <strong>${escapeHtml(source.document_name)}</strong>
        <span>${source.similarity_score == null ? "Similarity unavailable" : `Similarity ${(source.similarity_score * 100).toFixed(1)}%`}</span>
      </div>
      <p>${escapeHtml(source.retrieved_content)}</p>
    </div>`).join("") || `<p class="assistant-source-empty">${escapeHtml(emptyMessage)}</p>`;
}

function renderStringList(element, entries) {
  if (!element) return;
  element.innerHTML = (Array.isArray(entries) ? entries : [])
    .map((entry) => `<li>${escapeHtml(entry)}</li>`)
    .join("") || "<li>No workflow details were returned.</li>";
}

function renderConversation(element, entries) {
  if (!element) return;
  element.replaceChildren();
  (Array.isArray(entries) ? entries : []).forEach((entry) => {
    const turn = document.createElement("div");
    turn.className = "conversation-turn";
    const question = document.createElement("strong");
    question.textContent = `You: ${entry.question}`;
    const answer = document.createElement("div");
    answer.textContent = `AI: ${entry.answer}`;
    turn.append(question, answer);
    element.appendChild(turn);
  });
}

let lastGeneration = null;
let lastExplanation = null;
let generationRequestInProgress = false;
let explanationRequestInProgress = false;
let analysisRequestInProgress = false;

async function generateCode(regenerate = false) {
  if (generationRequestInProgress) return;
  const prompt = document.getElementById("generatePrompt").value.trim();
  const language = document.getElementById("generateLanguage").value;
  const button = regenerate
    ? document.getElementById("regenerateCode")
    : document.getElementById("generateButton");
  const otherButton = regenerate
    ? document.getElementById("generateButton")
    : document.getElementById("regenerateCode");
  const status = document.getElementById("generateStatus");
  if (!prompt) {
    status.textContent = "Describe what code you want to generate.";
    status.className = "analysis-status error";
    status.hidden = false;
    return;
  }
  generationRequestInProgress = true;
  if (otherButton) otherButton.disabled = true;
  setLoading(button, true, regenerate ? "Regenerating..." : "Generating...");
  status.textContent = "Generating code with Gemini...";
  status.className = "analysis-status loading";
  status.hidden = false;
  try {
    const data = await postAssistantRequest("/api/assistant/generate", {
      prompt,
      language,
    });
    lastGeneration = { sessionId: data.session_id, language, prompt };
    const result = data.result;
    highlightCode(document.getElementById("generatedCode"), result.code, language);
    document.getElementById("generatedExplanation").textContent = result.explanation;
    document.getElementById("generatedExpected").textContent =
      result.expected_output || "No expected output was provided.";
    renderLineExplanations(
      document.getElementById("generatedLineExplanations"),
      result.line_by_line
    );
    renderSources(
      document.getElementById("generatedSources"),
      data.sources,
      "No RAG retrieval was performed for this request."
    );
    document.getElementById("downloadGeneratedCode").hidden = language !== "Python";
    document.getElementById("generateConversation").replaceChildren();
    document.getElementById("generateFollowUp").hidden = false;
    document.getElementById("generateResults").hidden = false;
    status.textContent = data.rag_used
      ? "Code generated. Relevant Python knowledge was retrieved and shown below."
      : "Code generated. No RAG retrieval was used for this language/request.";
    status.className = "analysis-status success";
    document.getElementById("generateResults").scrollIntoView({
      behavior: "smooth",
      block: "start",
    });
  } catch (error) {
    status.textContent = `Code generation failed: ${error.message}`;
    status.className = "analysis-status error";
    showToast(status.textContent, "error");
  } finally {
    setLoading(button, false, regenerate ? "Regenerate" : "Generate code");
    if (otherButton) otherButton.disabled = false;
    generationRequestInProgress = false;
  }
}

document.getElementById("generateButton")?.addEventListener("click", () => generateCode());
document.getElementById("regenerateCode")?.addEventListener("click", () => generateCode(true));

document.getElementById("copyGeneratedCode")?.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(document.getElementById("generatedCode").textContent);
    showToast("Generated code copied.");
  } catch {
    showToast("Clipboard access was unavailable.", "error");
  }
});

document.getElementById("downloadGeneratedCode")?.addEventListener("click", () => {
  if (!lastGeneration || lastGeneration.language !== "Python") return;
  const blob = new Blob([document.getElementById("generatedCode").textContent], {
    type: "text/x-python;charset=utf-8",
  });
  const url = URL.createObjectURL(blob);
  const download = document.createElement("a");
  download.href = url;
  download.download = "generated_solution.py";
  download.click();
  URL.revokeObjectURL(url);
});

async function explainSourceCode() {
  if (explanationRequestInProgress) return;
  const code = document.getElementById("explainCode").value.trim();
  const language = document.getElementById("explainLanguage").value;
  const button = document.getElementById("explainButton");
  const status = document.getElementById("explainStatus");
  if (!code) {
    status.textContent = "Paste source code to explain.";
    status.className = "analysis-status error";
    status.hidden = false;
    return;
  }
  explanationRequestInProgress = true;
  setLoading(button, true, "Explaining...");
  status.textContent = "Analyzing your code...";
  status.className = "analysis-status loading";
  status.hidden = false;
  try {
    const data = await postAssistantRequest("/api/assistant/explain", {
      code,
      language,
    });
    lastExplanation = { sessionId: data.session_id, language, code };
    const result = data.result;
    highlightCode(document.getElementById("explainedCode"), code, language);
    document.getElementById("explanationSummary").textContent = result.summary;
    document.getElementById("explainedExpected").textContent =
      result.expected_output || "No expected output was provided.";
    renderStringList(document.getElementById("explanationWorkflow"), result.workflow);
    renderLineExplanations(
      document.getElementById("explainedLineItems"),
      result.line_by_line
    );
    document.getElementById("explainedSymbols").innerHTML =
      (Array.isArray(result.symbols) ? result.symbols : []).map((symbol) => `
        <div class="symbol-row">
          <strong>${escapeHtml(symbol.name)} <small>${escapeHtml(symbol.kind)}</small></strong>
          <span>${escapeHtml(symbol.explanation)}</span>
        </div>`).join("") || '<p class="assistant-source-empty">No important symbols were returned.</p>';
    renderSources(
      document.getElementById("explainedSources"),
      data.sources,
      "No RAG retrieval was needed for this explanation."
    );
    document.getElementById("explainConversation").replaceChildren();
    document.getElementById("explainFollowUp").hidden = false;
    document.getElementById("explainResults").hidden = false;
    status.textContent = data.rag_used
      ? "Explanation ready, with relevant debugging knowledge."
      : "Explanation ready. No RAG retrieval was needed for this code.";
    status.className = "analysis-status success";
    document.getElementById("explainResults").scrollIntoView({
      behavior: "smooth",
      block: "start",
    });
  } catch (error) {
    status.textContent = `Code explanation failed: ${error.message}`;
    status.className = "analysis-status error";
    showToast(status.textContent, "error");
  } finally {
    setLoading(button, false, "Explain code");
    explanationRequestInProgress = false;
  }
}

document.getElementById("explainButton")?.addEventListener("click", explainSourceCode);

document.getElementById("copyExplainedCode")?.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(document.getElementById("explainedCode").textContent);
    showToast("Source code copied.");
  } catch {
    showToast("Clipboard access was unavailable.", "error");
  }
});

async function submitFollowUp(mode) {
  const isGeneration = mode === "generate";
  const session = isGeneration ? lastGeneration : lastExplanation;
  if (!session) return;
  const questionElement = document.getElementById(
    isGeneration ? "generateFollowUpQuestion" : "explainFollowUpQuestion"
  );
  const question = questionElement.value.trim();
  const button = document.getElementById(
    isGeneration ? "sendGenerateFollowUp" : "sendExplainFollowUp"
  );
  const status = document.getElementById(
    isGeneration ? "generateFollowUpStatus" : "explainFollowUpStatus"
  );
  if (!question) {
    status.textContent = "Enter a follow-up question.";
    status.className = "analysis-status error";
    status.hidden = false;
    return;
  }
  setLoading(button, true, "Sending...");
  status.textContent = "Sending your follow-up to Gemini...";
  status.className = "analysis-status loading";
  status.hidden = false;
  try {
    const data = await postAssistantRequest(
      `/api/assistant/${session.sessionId}/follow-up`,
      { question }
    );
    const conversation = document.getElementById(
      isGeneration ? "generateConversation" : "explainConversation"
    );
    renderConversation(conversation, data.session.follow_ups);
    if (isGeneration && data.follow_up.updated_code) {
      highlightCode(
        document.getElementById("generatedCode"),
        data.follow_up.updated_code,
        session.language
      );
      renderLineExplanations(
        document.getElementById("generatedLineExplanations"),
        data.follow_up.line_by_line
      );
    }
    if (data.follow_up.explanation) {
      document.getElementById(
        isGeneration ? "generatedExplanation" : "explanationSummary"
      ).textContent = data.follow_up.explanation;
    }
    questionElement.value = "";
    status.textContent = "Follow-up answered and saved to history.";
    status.className = "analysis-status success";
  } catch (error) {
    status.textContent = `Follow-up failed: ${error.message}`;
    status.className = "analysis-status error";
    showToast(status.textContent, "error");
  } finally {
    setLoading(button, false, "Send");
  }
}

document.getElementById("sendGenerateFollowUp")?.addEventListener("click", () => {
  submitFollowUp("generate");
});
document.getElementById("sendExplainFollowUp")?.addEventListener("click", () => {
  submitFollowUp("explain");
});

if (codeEditor) {
  codeEditor.addEventListener("keydown", (event) => {
    if (event.key === "Tab") {
      event.preventDefault();
      const start = codeEditor.selectionStart;
      codeEditor.setRangeText("    ", start, codeEditor.selectionEnd, "end");
    }
  });

  document.getElementById("clearButton").addEventListener("click", () => {
    codeEditor.value = "";
    document.getElementById("fileName").textContent = "untitled.py";
    resultsPanel.hidden = true;
  });

  document.getElementById("exampleButton").addEventListener("click", () => {
    codeEditor.value = `numbers = [10, 20, 30]\nprint(numbers[3])`;
    document.getElementById("fileName").textContent = "example.py";
  });

  document.getElementById("fileUpload").addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    try {
      const response = await fetch("/api/upload", { method: "POST", body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Upload failed.");
      codeEditor.value = data.code;
      document.getElementById("fileName").textContent = data.filename;
      showToast("Python file uploaded.");
    } catch (error) {
      showToast(error.message, "error");
    } finally {
      event.target.value = "";
    }
  });

  analyzeButton.addEventListener("click", async () => {
    if (analysisRequestInProgress || analyzeButton.disabled) return;
    const code = codeEditor.value;
    if (!code.trim()) {
      showAnalysisStatus("Paste or upload Python code before starting analysis.", "error");
      showToast("Paste or upload Python code first.", "error");
      codeEditor.focus();
      return;
    }
    analysisRequestInProgress = true;
    analyzeButton.disabled = true;
    analyzeButton.classList.add("loading");
    analyzeButton.querySelector(".button-label").textContent = "Analyzing...";
    const requestController = new AbortController();
    const timeoutId = setTimeout(() => requestController.abort(), 100000);
    showAnalysisStatus("Analyzing your code...", "loading");
    try {
      const response = await fetch("/api/analyze", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Accept": "text/event-stream",
        },
        body: JSON.stringify({ code }),
        signal: requestController.signal,
      });
      const data = await readAnalysisResponse(
        response,
        (message) => showAnalysisStatus(message, "loading")
      );
      renderResult(data);
      showAnalysisStatus("Analysis completed. Review the report and retrieved sources below.", "success");
      showToast("Debugging analysis complete.");
    } catch (error) {
      const message = error.name === "AbortError"
        ? "The analysis request timed out. Please try again."
        : error instanceof Error ? error.message : String(error);
      showAnalysisStatus(`Analysis failed: ${message}`, "error");
      showToast(`Analysis failed: ${message}`, "error");
    } finally {
      clearTimeout(timeoutId);
      analysisRequestInProgress = false;
      analyzeButton.disabled = false;
      analyzeButton.classList.remove("loading");
      analyzeButton.querySelector(".button-label").textContent = "Analyze code";
    }
  });
}

function renderResult(data) {
  if (!data || !data.result || typeof data.result !== "object") {
    throw new Error("The server response did not contain a valid analysis result.");
  }
  const result = data.result;
  resultsPanel.hidden = false;
  const detectedIssues = Array.isArray(result.issues) ? result.issues : [];
  document.getElementById("detectedIssues").innerHTML = detectedIssues.length
    ? detectedIssues.map((issue, index) => `
      <li class="detected-issue">
        <div class="detected-issue-heading">
          <strong>Issue ${index + 1}: ${escapeHtml(issue.type || "Code issue")}</strong>
          <span>Line ${escapeHtml(issue.line == null ? "—" : issue.line)}</span>
        </div>
        <code class="detected-issue-code">${escapeHtml(issue.code_line || "")}</code>
        <p>${escapeHtml(issue.description || issue.message || "")}</p>
        <p><strong>Suggested correction:</strong> ${escapeHtml(issue.suggested_correction || issue.suggestion || "")}</p>
        <small>Confidence: ${Math.round(Number(issue.confidence || 0) * 100)}%</small>
      </li>`).join("")
    : '<li class="assistant-source-empty">No static issues were detected.</li>';
  document.getElementById("errorType").textContent = result.error_type || "None";
  document.getElementById("errorLine").textContent =
    result.error_line == null ? "—" : result.error_line;
  document.getElementById("errorSeverity").textContent = result.severity || "low";
  document.getElementById("errorMessage").textContent = result.error_message || "No message";
  document.getElementById("rootCause").textContent = result.root_cause || "No root cause reported.";
  document.getElementById("explanation").textContent = result.explanation || "";
  document.getElementById("beforeCode").textContent = codeEditor.value;
  document.getElementById("correctedCode").textContent =
    result.corrected_code || codeEditor.value;

  const steps = document.getElementById("debuggingSteps");
  steps.innerHTML = (result.debugging_steps || [])
    .map((item) => `<li>${escapeHtml(item)}</li>`).join("");
  const practices = document.getElementById("best_practices") || document.getElementById("bestPractices");
  practices.innerHTML = (result.best_practices || [])
    .map((item) => `<li>${escapeHtml(item)}</li>`).join("");

  document.getElementById("ragSources").innerHTML = (Array.isArray(data.sources) ? data.sources : [])
    .map((source) => `
      <div class="source-item">
        <div class="source-meta">
          <strong>${escapeHtml(source.document_name)}</strong>
          <span>${source.similarity_score == null ? "Similarity unavailable" : `Similarity ${(source.similarity_score * 100).toFixed(1)}%`}</span>
        </div>
        <p>${escapeHtml(source.retrieved_content)}</p>
      </div>`).join("") || '<p class="text-muted">No RAG sources were retrieved.</p>';
  resultsPanel.scrollIntoView({ behavior: "smooth", block: "start" });
}

document.getElementById("copyCodeButton")?.addEventListener("click", async () => {
  const text = document.getElementById("correctedCode").textContent;
  try {
    await navigator.clipboard.writeText(text);
    showToast("Corrected code copied.");
  } catch {
    showToast("Clipboard access was unavailable.", "error");
  }
});

document.querySelectorAll(".activity-item").forEach((item) => {
  item.addEventListener("click", () => openHistorySession(item.dataset.sessionId));
});

async function openHistorySession(id) {
  const modal = document.getElementById("historyModal");
  if (modal) {
    await loadHistoryModal(id);
    return;
  }
  try {
    const response = await fetch(`/api/history/${id}`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    if (data.mode === "generate" || data.mode === "explain") {
      restoreAssistantSession(data);
      return;
    }
    codeEditor.value = data.original_code;
    document.getElementById("fileName").textContent = "session-" + id + ".py";
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (error) {
    showToast(error.message, "error");
  }
}

function restoreAssistantSession(data) {
  const details = data.details || {};
  if (data.mode === "generate") {
    selectMode("generate");
    document.getElementById("generatePrompt").value = data.prompt || "";
    document.getElementById("generateLanguage").value = data.language || "Python";
    highlightCode(
      document.getElementById("generatedCode"),
      data.generated_code || "",
      data.language
    );
    document.getElementById("generatedExplanation").textContent = data.explanation || "";
    document.getElementById("generatedExpected").textContent =
      details.expected_output || "No expected output was provided.";
    renderLineExplanations(
      document.getElementById("generatedLineExplanations"),
      details.line_by_line
    );
    renderSources(
      document.getElementById("generatedSources"),
      data.sources,
      "No RAG retrieval was used for this request."
    );
    document.getElementById("downloadGeneratedCode").hidden = data.language !== "Python";
    document.getElementById("generateFollowUp").hidden = false;
    document.getElementById("generateResults").hidden = false;
    lastGeneration = {
      sessionId: Number(String(data.id).replace("assistant-", "")),
      language: data.language,
      prompt: data.prompt,
    };
    renderConversation(
      document.getElementById("generateConversation"),
      data.follow_ups
    );
  } else {
    selectMode("explain");
    document.getElementById("explainCode").value = data.prompt || "";
    document.getElementById("explainLanguage").value = data.language || "Python";
    highlightCode(
      document.getElementById("explainedCode"),
      data.prompt || "",
      data.language
    );
    document.getElementById("explanationSummary").textContent =
      details.summary || data.explanation || "";
    document.getElementById("explainedExpected").textContent =
      details.expected_output || "No expected output was provided.";
    renderStringList(document.getElementById("explanationWorkflow"), details.workflow);
    renderLineExplanations(
      document.getElementById("explainedLineItems"),
      details.line_by_line
    );
    document.getElementById("explainedSymbols").innerHTML =
      (Array.isArray(details.symbols) ? details.symbols : []).map((symbol) => `
        <div class="symbol-row">
          <strong>${escapeHtml(symbol.name)} <small>${escapeHtml(symbol.kind)}</small></strong>
          <span>${escapeHtml(symbol.explanation)}</span>
        </div>`).join("") || '<p class="assistant-source-empty">No important symbols were returned.</p>';
    renderSources(
      document.getElementById("explainedSources"),
      data.sources,
      "No RAG retrieval was needed for this explanation."
    );
    document.getElementById("explainFollowUp").hidden = false;
    document.getElementById("explainResults").hidden = false;
    lastExplanation = {
      sessionId: Number(String(data.id).replace("assistant-", "")),
      language: data.language,
      code: data.prompt,
    };
    renderConversation(
      document.getElementById("explainConversation"),
      data.follow_ups
    );
  }
  window.scrollTo({ top: 0, behavior: "smooth" });
}

async function loadHistory() {
  const list = document.getElementById("historyList");
  if (!list) return;
  const search = document.getElementById("historySearch").value.trim();
  const response = await fetch(`/api/history${search ? `?search=${encodeURIComponent(search)}` : ""}`);
  const data = await response.json();
  list.innerHTML = data.map((item) => `
    <div class="history-row">
      <small>#${escapeHtml(item.id)}</small>
      <div><strong>${escapeHtml(item.error_type || "Analysis complete")}</strong><br><small>${escapeHtml(item.mode || "debug")} · ${escapeHtml(item.created_at || "")}</small></div>
      <small>${escapeHtml(item.error_message || "")}</small>
      <button class="open-history" data-id="${item.id}">Open</button>
      <button class="delete-history" data-id="${item.id}" aria-label="Delete">×</button>
    </div>`).join("") || '<div class="empty-state">No matching sessions.</div>';
  list.querySelectorAll(".open-history").forEach((button) => button.addEventListener("click", () => loadHistoryModal(button.dataset.id)));
  list.querySelectorAll(".delete-history").forEach((button) => button.addEventListener("click", () => deleteHistory(button.dataset.id)));
}

async function loadHistoryModal(id) {
  try {
    const response = await fetch(`/api/history/${id}`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    document.getElementById("historyModalTitle").textContent =
      data.error_type || "Analysis complete";
    document.getElementById("historyModalDetails").textContent =
      `${data.mode || "debug"} · ${data.language || "Python"} · ${data.prompt || ""}`;
    document.getElementById("historyModalExplanation").textContent =
      data.explanation || "";
    document.getElementById("historyModalCode").textContent = data.original_code || "";
    document.getElementById("historyModalFollowUps").innerHTML =
      (Array.isArray(data.follow_ups) ? data.follow_ups : []).map((item) => `
        <div class="conversation-turn">
          <strong>${escapeHtml(item.question)}</strong>
          <div>${escapeHtml(item.answer)}</div>
        </div>`).join("");
    document.getElementById("historyModal").hidden = false;
  } catch (error) {
    showToast(error.message, "error");
  }
}

async function deleteHistory(id) {
  if (!window.confirm("Delete this debugging session?")) return;
  const response = await fetch(`/api/history/${id}`, { method: "DELETE" });
  if (response.ok) {
    showToast("Session deleted.");
    loadHistory();
  } else {
    showToast("Could not delete the session.", "error");
  }
}

document.getElementById("historySearch")?.addEventListener("input", loadHistory);
document.getElementById("closeHistoryModal")?.addEventListener("click", () => {
  document.getElementById("historyModal").hidden = true;
});
loadHistory();
