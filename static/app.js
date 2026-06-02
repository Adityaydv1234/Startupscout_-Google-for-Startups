const queryInput = document.getElementById("query");
const statusEl = document.getElementById("status");
const resultsEl = document.getElementById("results");
const filterSource = document.getElementById("filter-source");
const filterStatus = document.getElementById("filter-status");
const filterIndustry = document.getElementById("filter-industry");
const searchKbd = document.getElementById("search-kbd");

const SOURCE_LABELS = {
  yc: "Y Combinator",
  a16z: "a16z",
  spc: "South Park Commons",
  sequoia: "Sequoia",
};

const EXAMPLE_QUERIES = [
  "AI coding assistant for developers",
  "Help restaurants manage delivery orders",
  "Fintech payments infrastructure",
  "Healthcare drug discovery with AI",
  "Cybersecurity for enterprise",
  "Climate tech carbon capture",
];

let debounceTimer = null;

async function loadFilters() {
  try {
    const resp = await fetch("/api/filters");
    const data = await resp.json();

    (data.sources || []).forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s;
      opt.textContent = SOURCE_LABELS[s] || s;
      filterSource.appendChild(opt);
    });

    (data.statuses || []).forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s;
      opt.textContent = s;
      filterStatus.appendChild(opt);
    });

    (data.industries || []).forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s;
      opt.textContent = s;
      filterIndustry.appendChild(opt);
    });
  } catch {
    /* filters are optional */
  }
}

function truncate(text, maxLen = 220) {
  if (!text || text.length <= maxLen) return text || "";
  return text.slice(0, maxLen).trimEnd() + "...";
}

function statusClass(status) {
  const s = (status || "").toLowerCase();
  if (s === "active") return "status-active";
  if (s === "acquired") return "status-acquired";
  if (s === "public" || s === "ipo") return "status-public";
  if (s === "inactive" || s === "exited") return "status-inactive";
  return "";
}

function sourceClass(source) {
  return `source-${source || "unknown"}`;
}

function scoreClass(score) {
  if (score >= 0.55) return "score-high";
  if (score >= 0.45) return "score-mid";
  return "score-low";
}

function escapeHtml(str) {
  const d = document.createElement("div");
  d.textContent = str;
  return d.innerHTML;
}

function renderLanding() {
  const examples = EXAMPLE_QUERIES.map(
    (q) => `<button class="example-query" data-query="${escapeHtml(q)}">${escapeHtml(q)}</button>`
  ).join("");

  resultsEl.innerHTML = `
    <div class="empty-state">
      <div class="icon">&#128269;</div>
      <p>Describe a problem, product idea, or market — we'll find startups working in the same space.</p>
      <div class="example-queries">${examples}</div>
    </div>`;

  resultsEl.querySelectorAll(".example-query").forEach((btn) => {
    btn.addEventListener("click", () => {
      queryInput.value = btn.dataset.query;
      queryInput.focus();
      doSearch();
    });
  });
}

function renderResults(data) {
  if (!data.results || data.results.length === 0) {
    resultsEl.innerHTML = `
      <div class="empty-state">
        <div class="icon">&#128269;</div>
        <p>No matching startups found. Try rephrasing your query or broadening your filters.</p>
      </div>`;
    return;
  }

  resultsEl.innerHTML = data.results
    .map((c) => {
      const tags = (c.tags || [])
        .slice(0, 4)
        .map((t) => `<span class="pill">${escapeHtml(t)}</span>`)
        .join("");

      const industries = (c.industries || [])
        .slice(0, 3)
        .map((t) => `<span class="pill">${escapeHtml(t)}</span>`)
        .join("");

      const logo = c.logo_url
        ? `<img class="card-logo" src="${c.logo_url}" alt="" loading="lazy" onerror="this.style.display='none'">`
        : `<div class="card-logo" style="background:#27272a"></div>`;

      const sourceLabel = SOURCE_LABELS[c.source] || c.source || "";
      const pct = (c.score * 100).toFixed(0);

      const footerParts = [];
      if (c.website)
        footerParts.push(`<a href="${c.website}" target="_blank" rel="noopener">Website</a>`);
      if (c.source_url)
        footerParts.push(`<a href="${c.source_url}" target="_blank" rel="noopener">${escapeHtml(sourceLabel)}</a>`);
      if (c.team_size)
        footerParts.push(`<span class="meta-text">${c.team_size} people</span>`);
      if (c.location)
        footerParts.push(`<span class="meta-text">${escapeHtml(c.location)}</span>`);
      if ((c.founders || []).length)
        footerParts.push(`<span class="meta-text">By ${escapeHtml(c.founders.slice(0, 3).join(", "))}</span>`);

      return `
        <div class="card">
          <div class="card-header">
            ${logo}
            <div class="card-title">
              <h3>${escapeHtml(c.name)}</h3>
              <div class="one-liner">${escapeHtml(c.one_liner || "")}</div>
            </div>
            <div class="card-score ${scoreClass(c.score)}">${pct}%</div>
          </div>
          <div class="card-description">${escapeHtml(truncate(c.long_description, 240))}</div>
          <div class="card-meta">
            <span class="pill ${sourceClass(c.source)}">${escapeHtml(sourceLabel)}</span>
            ${c.batch ? `<span class="pill batch">${escapeHtml(c.batch)}</span>` : ""}
            ${c.status ? `<span class="pill ${statusClass(c.status)}">${escapeHtml(c.status)}</span>` : ""}
            ${tags}
            ${industries}
          </div>
          <div class="card-footer">${footerParts.join("")}</div>
        </div>`;
    })
    .join("");
}

async function doSearch() {
  const q = queryInput.value.trim();
  if (!q) {
    statusEl.textContent = "";
    statusEl.className = "status";
    renderLanding();
    return;
  }

  statusEl.textContent = "Searching";
  statusEl.className = "status loading";

  const params = new URLSearchParams({ q });
  if (filterSource.value) params.set("source", filterSource.value);
  if (filterStatus.value) params.set("status", filterStatus.value);
  if (filterIndustry.value) params.set("industry", filterIndustry.value);

  try {
    const resp = await fetch(`/api/search?${params}`);
    const data = await resp.json();
    statusEl.textContent = `${data.count} startup${data.count !== 1 ? "s" : ""} found`;
    statusEl.className = "status";
    renderResults(data);
    if (window.umami) umami.track("search", { query: q, results: data.count });
  } catch (err) {
    statusEl.textContent = "Search failed — check your connection";
    statusEl.className = "status";
    console.error(err);
  }
}

queryInput.addEventListener("input", () => {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(doSearch, 400);
});

filterSource.addEventListener("change", doSearch);
filterStatus.addEventListener("change", doSearch);
filterIndustry.addEventListener("change", doSearch);

queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    clearTimeout(debounceTimer);
    doSearch();
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key === "/" && document.activeElement !== queryInput) {
    e.preventDefault();
    queryInput.focus();
  }
});

queryInput.addEventListener("focus", () => {
  if (searchKbd) searchKbd.style.display = "none";
});

queryInput.addEventListener("blur", () => {
  if (searchKbd && !queryInput.value) searchKbd.style.display = "";
});

loadFilters();
renderLanding();
