(() => {
  const COLORS = {"World":"var(--world)","Sports":"var(--sports)","Business":"var(--business)","Sci/Tech":"var(--tech)"};
  const $ = (id) => document.getElementById(id);
  const text = $("text"), go = $("go");

  // ---------- tabs ----------
  const tabs = ["classify", "perf", "about"];
  function showTab(name) {
    tabs.forEach((t) => {
      $("tab-" + t).setAttribute("aria-selected", String(t === name));
      $("panel-" + t).hidden = t !== name;
    });
    if (name === "perf") loadMetrics();
    history.replaceState(null, "", "#" + name);
  }
  tabs.forEach((t) => $("tab-" + t).addEventListener("click", () => showTab(t)));

  // ---------- classify ----------
  text.addEventListener("input", () => { $("count").textContent = `${text.value.length} / 5000`; });
  text.addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") classify(); });
  $("clear").addEventListener("click", () => {
    text.value = ""; text.dispatchEvent(new Event("input"));
    $("result").hidden = true; $("error").hidden = true; $("empty").hidden = false; text.focus();
  });
  go.addEventListener("click", classify);

  const pct = (p) => (p * 100 >= 99.5 ? "100%" : (p * 100).toFixed(p < 0.1 ? 1 : 0) + "%");

  async function classify() {
    const value = text.value.trim();
    $("error").hidden = true;
    go.disabled = true; go.textContent = "Classifying…";
    try {
      const res = await fetch("/api/predict", {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({text: value}),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Something went wrong.");
      render(data);
    } catch (err) {
      $("empty").hidden = true; $("result").hidden = true;
      $("error").hidden = false; $("error").textContent = err.message;
    } finally {
      go.disabled = false; go.textContent = "Classify article";
    }
  }

  function render(d) {
    $("empty").hidden = true; $("result").hidden = false;
    const v = $("verdict");
    v.style.setProperty("--c", COLORS[d.label]);
    v.classList.remove("pop"); void v.offsetWidth; v.classList.add("pop");
    $("v-label").textContent = d.label;
    $("v-sub").textContent = d.agreement === d.n_models
      ? `All ${d.n_models} models agree`
      : `${d.agreement} of ${d.n_models} models agree`;

    const warn = $("warn");
    const best = Math.max(...Object.values(d.models).map((m) => m.confidence));
    if (d.known_words < 3) {
      warn.hidden = false; warn.textContent = "Only a few words were recognised, so this result is unreliable. Try a longer text.";
    } else if (best < 0.5 || d.agreement < d.n_models) {
      warn.hidden = false; warn.textContent = "The models are not fully sure about this one. The text may mix several topics.";
    } else { warn.hidden = true; }

    $("models").innerHTML = Object.values(d.models).map((m) => {
      const rows = Object.entries(m.probabilities).sort((a, b) => b[1] - a[1]).map(([l, p], i) => `
        <div class="bar-row ${i === 0 ? "top" : ""}">
          <span class="lbl">${l}</span>
          <div class="bar-track"><div class="bar-fill" data-w="${(p * 100).toFixed(1)}" style="background:${COLORS[l]}"></div></div>
          <span class="pct">${pct(p)}</span>
        </div>`).join("");
      return `<div class="model">
        <div class="model-head"><span class="model-name">${m.name}</span>
        <span class="model-pick">predicts <b>${m.label}</b></span></div>
        <div class="bars">${rows}</div></div>`;
    }).join("");
    requestAnimationFrame(() => document.querySelectorAll(".bar-fill").forEach((b) => (b.style.width = b.dataset.w + "%")));

    $("terms").innerHTML = d.key_terms.length
      ? d.key_terms.map((t) => `<span class="term" style="--c:${COLORS[d.label]}">${escapeHtml(t.term)}</span>`).join("")
      : `<span class="muted">No strong keywords found.</span>`;
  }

  function escapeHtml(s) {
    return s.replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  }

  // ---------- samples ----------
  fetch("/api/samples").then((r) => r.json()).then((items) => {
    const picks = [0, 4, 8, 12].map((start) => items.slice(start, start + 4)).map((g) => g[0]).filter(Boolean);
    const extra = items.filter((_, i) => i % 4 === 1).slice(0, 2);
    $("samples").innerHTML = [...picks, ...extra].map((s, i) => `
      <button class="chip" type="button" data-i="${i}">
        <i class="dot" style="background:${COLORS[s.label]}"></i><span class="t">${escapeHtml(s.text)}</span>
      </button>`).join("");
    const list = [...picks, ...extra];
    $("samples").addEventListener("click", (e) => {
      const b = e.target.closest(".chip"); if (!b) return;
      text.value = list[b.dataset.i].text; text.dispatchEvent(new Event("input")); classify();
    });
  }).catch(() => {});

  // ---------- performance ----------
  let loaded = false;
  async function loadMetrics() {
    if (loaded) return;
    const m = await (await fetch("/api/metrics")).json();
    if (!m.models) { $("perf-table-wrap").innerHTML = "<p class='muted'>No metrics found. Run <code>python -m src.train</code>.</p>"; return; }
    loaded = true;
    const keys = Object.keys(m.models);
    const bestAcc = Math.max(...keys.map((k) => m.models[k].accuracy));
    $("perf-lede").textContent = `Evaluated on the ${m.n_test.toLocaleString()} articles of the AG News test set that no model saw during training. Models were trained on ${m.n_train.toLocaleString()} articles using ${m.n_features.toLocaleString()} TF-IDF features.`;
    $("perf-table-wrap").innerHTML = `<div class="table-scroll"><table>
      <thead><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>Training time</th></tr></thead><tbody>` +
      keys.map((k) => { const x = m.models[k];
        return `<tr><td>${x.name}</td><td class="${x.accuracy === bestAcc ? "best" : ""}">${(x.accuracy * 100).toFixed(2)}%</td>
        <td>${(x.macro_f1 * 100).toFixed(2)}%</td><td>${x.train_seconds}s</td></tr>`; }).join("") + `</tbody></table></div>`;
    $("cms").innerHTML = keys.map((k) => `<figure><img loading="lazy" src="/static/results/cm_${k}.png" alt="Confusion matrix for ${m.models[k].name}"></figure>`).join("");
    $("f1-table-wrap").innerHTML = `<div class="table-scroll"><table><thead><tr><th>Category</th>` +
      keys.map((k) => `<th>${m.models[k].name}</th>`).join("") + `</tr></thead><tbody>` +
      m.labels.map((l) => `<tr><td><i class="dot" style="display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px;background:${COLORS[l]}"></i>${l}</td>` +
        keys.map((k) => `<td>${(m.models[k].per_class[l]["f1-score"] * 100).toFixed(1)}%</td>`).join("") + `</tr>`).join("") +
      `</tbody></table></div>`;
  }

  const initial = location.hash.slice(1);
  if (tabs.includes(initial)) showTab(initial);
})();
