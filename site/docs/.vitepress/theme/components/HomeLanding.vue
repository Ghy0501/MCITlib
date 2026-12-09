<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2025-2026 MCITlib authors -->
<script setup lang="ts">
import { computed, ref } from 'vue'
import { withBase } from 'vitepress'
import catalog from '../../data/catalog.json'
import results from '../../data/results.json'
import ArchitectureDiagram from './ArchitectureDiagram.vue'

const showAffiliations = ref(false)
const copiedCli = ref(false)
const copiedBib = ref(false)

const cliSnippet = `# Pre-flight check, resumable continual training, general eval, and CL metrics
mcitlib doctor  --backbone llava --method lora_ft --benchmark mllm_dcl --gpus 0,1
mcitlib train   --backbone llava --method lora_ft --benchmark mllm_dcl --gpus 0,1 --resume
mcitlib eval    --backbone llava --method lora_ft --benchmark general  --gpus 0,1
mcitlib metrics --backbone llava --method lora_ft --benchmark mllm_dcl`

const resultSummary = computed(() => {
  let total = 0
  let completed = 0
  const entries = results.entries as Record<
    string,
    Record<string, Record<string, { status: string; by_source?: Record<string, { status: string }> }>>
  >
  for (const backbone of Object.values(entries)) {
    for (const [benchId, bench] of Object.entries(backbone)) {
      if (benchId === 'general') {
        for (const item of Object.values(bench)) {
          const sources = ['ucit', 'mllm_dcl']
          for (const src of sources) {
            total += 1
            const st = item.by_source?.[src]?.status ?? (src === 'ucit' ? item.status : 'pending')
            if (st === 'completed') completed += 1
          }
        }
      } else {
        for (const item of Object.values(bench)) {
          total += 1
          if (item.status === 'completed') completed += 1
        }
      }
    }
  }
  return { total, completed }
})

async function copyText(value: string, target: 'cli' | 'bib') {
  try {
    await navigator.clipboard.writeText(value)
  } catch {
    const area = document.createElement('textarea')
    area.value = value
    document.body.appendChild(area)
    area.select()
    document.execCommand('copy')
    document.body.removeChild(area)
  }
  if (target === 'cli') {
    copiedCli.value = true
    setTimeout(() => { copiedCli.value = false }, 1800)
  } else {
    copiedBib.value = true
    setTimeout(() => { copiedBib.value = false }, 1800)
  }
}
</script>

<template>
  <div class="mcit-page">
    <!-- Hero -->
    <header class="hero-box">
      <div class="hero-badges">
        <span class="mcit-pill mcit-pill--blue">{{ catalog.paper.license }} License</span>
        <span class="mcit-pill mcit-pill--amber">{{ catalog.paper.version }} Modular Release</span>
        <span class="mcit-pill mcit-pill--green">Image &amp; Video MLLMs</span>
      </div>

      <h1 class="hero-title">{{ catalog.paper.title }}</h1>

      <p class="hero-subtitle">
        A unified PyTorch library and dual-axis benchmark suite that decouples continual learning algorithms from upstream MLLM backbones behind declarative YAML configs, isolated environments, and deterministic GPU scaling.
      </p>

      <div class="hero-authors">
        <span v-for="(author, idx) in catalog.paper.authors" :key="author.name" class="author-chip">
          {{ author.name }}<sup>{{ author.affiliations.join(',') }}{{ author.corresponding ? '*' : '' }}</sup><span v-if="idx < catalog.paper.authors.length - 1">,</span>
        </span>
      </div>

      <div class="affil-toggle-row">
        <button class="affil-toggle" type="button" @click="showAffiliations = !showAffiliations">
          {{ showAffiliations ? 'Hide affiliations' : 'Show affiliations (5 institutions, * corresponding author)' }}
        </button>
      </div>

      <ol v-if="showAffiliations" class="affil-list">
        <li v-for="affil in catalog.paper.affiliations" :key="affil.id">
          <sup>{{ affil.id }}</sup> {{ affil.name }}
        </li>
      </ol>

      <div class="hero-actions">
        <a class="mcit-btn mcit-btn--primary" :href="withBase('/leaderboard.html')">Explore Leaderboard</a>
        <a class="mcit-btn" :href="withBase('/guide/')">Documentation</a>
        <a class="mcit-btn" :href="withBase('/ecosystem.html')">Ecosystem (17×4)</a>
        <a class="mcit-btn" :href="catalog.paper.githubUrl" target="_blank" rel="noreferrer">GitHub</a>
        <a class="mcit-btn" :href="catalog.paper.arxivUrl" target="_blank" rel="noreferrer">arXiv</a>
        <a class="mcit-btn" href="#citation">BibTeX</a>
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-value">{{ catalog.methods.length }}</div>
          <div class="kpi-label">Continual Learning Methods</div>
          <div class="kpi-meta">Replay, Subspace, MoE &amp; Prompt/Merge</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-value">{{ catalog.backbones.length }}</div>
          <div class="kpi-label">Multimodal Backbones</div>
          <div class="kpi-meta">LLaVA, InternVL, Video-LLaVA, VideoLLaMA2</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-value">4 + 2</div>
          <div class="kpi-label">MCIT &amp; General Suites</div>
          <div class="kpi-meta">UCIT, DCL, ACL, CL-VISTA + Img (4) / Vid (5)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-value">6</div>
          <div class="kpi-label">Isolated Env Profiles</div>
          <div class="kpi-meta">Pinned transformers &amp; deepspeed stacks</div>
        </div>
      </div>
    </header>

    <!-- Architecture -->
    <section class="mcit-section">
      <div class="mcit-section-head">
        <div>
          <h2 class="mcit-section-title">Modular Three-Layer Architecture</h2>
          <p class="mcit-section-sub">
            Hover or click any layer to inspect how MCITlib separates orchestration, shared continual tuners, backbone environments, and dual-axis evaluation.
          </p>
        </div>
      </div>

      <ArchitectureDiagram />

      <div class="highlight-grid">
        <a
          v-for="item in catalog.highlights"
          :key="item.title"
          class="mcit-card highlight-card"
          :href="withBase(item.link)"
        >
          <span class="mcit-pill mcit-pill--slate">{{ item.tag }}</span>
          <h3 class="highlight-title">{{ item.title }}</h3>
          <p class="highlight-desc">{{ item.description }}</p>
        </a>
      </div>
    </section>

    <!-- Comparison Table -->
    <section class="mcit-section">
      <div class="mcit-section-head">
        <div>
          <h2 class="mcit-section-title">Comparison with Continual Learning Libraries</h2>
          <p class="mcit-section-sub">
            MCITlib unifies continual method breadth, image–video MLLM support, isolated dependency stacks, and CLI automation under Apache-2.0.
          </p>
        </div>
      </div>

      <div class="mcit-table-wrap">
        <table class="mcit-table">
          <thead>
            <tr>
              <th>Library</th>
              <th>Modality</th>
              <th class="mcit-num">MCIT Alg.</th>
              <th>Backbones</th>
              <th>Interface</th>
              <th>Env Isolation</th>
              <th>License</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in catalog.libraryComparison" :key="row.library" :class="{ 'row-ours': row.ours }">
              <td>
                <strong>{{ row.library }}</strong>
                <span class="row-ref"> ({{ row.reference }})</span>
              </td>
              <td>{{ row.modality }}</td>
              <td class="mcit-num">{{ row.mcitAlg }}</td>
              <td>{{ row.backbones }}</td>
              <td>{{ row.interface }}</td>
              <td>
                <span :class="row.envIsol ? 'mark-yes' : 'mark-no'">
                  {{ row.envIsol ? `✓ (${row.envDetail})` : '✗' }}
                </span>
              </td>
              <td>{{ row.license }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="compare-footnote">
        <em>Env Isolation</em> denotes pinned per-method/backbone runtime environment profiles.
      </p>
    </section>

    <!-- Quick Start + Results Hub -->
    <section class="mcit-section split-grid">
      <div class="mcit-card terminal-card">
        <div class="terminal-head">
          <div>
            <span class="mcit-pill mcit-pill--green">Unified CLI Workflow</span>
            <h2 class="card-h2">Run Every Method Uniformly</h2>
          </div>
          <button class="mcit-btn mcit-btn--sm" type="button" @click="copyText(cliSnippet, 'cli')">
            {{ copiedCli ? 'Copied!' : 'Copy CLI' }}
          </button>
        </div>
        <pre class="cli-pre"><code>{{ cliSnippet }}</code></pre>
        <div class="card-footer-links">
          <a class="mcit-btn mcit-btn--sm" :href="withBase('/guide/public-start.html')">Setup &amp; Weights →</a>
          <a class="mcit-btn mcit-btn--sm" :href="withBase('/guide/benchmark-inputs.html')">Benchmark Layout →</a>
        </div>
      </div>

      <div class="mcit-card">
        <span class="mcit-pill mcit-pill--amber">Dual-Axis Evaluation Hub</span>
        <h2 class="card-h2">Track Continual &amp; General Retention</h2>
        <p class="card-copy">
          All <strong>17 continual methods</strong> across <strong>4 image and video backbones</strong> are tracked in one schema-validated leaderboard reporting continual metrics (<strong>MFT</strong>, <strong>MFN</strong>, <strong>MAA</strong>, <strong>BWT</strong>), expandable <strong>N × N lower-triangular matrices</strong>, efficiency telemetry (<code class="mcit-code-inline">mcitlib efficiency</code>), and general-capability scores across both image (POPE, MME, MMBench, SEED-Bench) and video (MVBench, NExT-QA, LongVideoBench, MMBench-Video, MMVU) suites.
        </p>
        <div class="sync-status-box">
          <div class="sync-status-metric">
            <strong>{{ resultSummary.completed }} / {{ resultSummary.total }}</strong> runs published
          </div>
          <div class="sync-status-note">
            {{ results.notes }}
          </div>
        </div>
        <div class="card-footer-links">
          <a class="mcit-btn mcit-btn--primary mcit-btn--sm" :href="withBase('/leaderboard.html')">Open Interactive Leaderboard</a>
          <a class="mcit-btn mcit-btn--sm" :href="withBase('/guide/reports.html')">Report Schema</a>
        </div>
      </div>
    </section>

    <!-- Citation & Licensing -->
    <section id="citation" class="mcit-section">
      <div class="mcit-card">
        <div class="terminal-head">
          <div>
            <span class="mcit-pill mcit-pill--slate">Citation &amp; Provenance</span>
            <h2 class="card-h2">Cite MCITlib</h2>
          </div>
          <button class="mcit-btn mcit-btn--sm" type="button" @click="copyText(catalog.paper.bibtex, 'bib')">
            {{ copiedBib ? 'Copied!' : 'Copy BibTeX' }}
          </button>
        </div>
        <pre class="bib-pre"><code>{{ catalog.paper.bibtex }}</code></pre>
        <p class="license-note">
          Released under the <strong>Apache License 2.0</strong> (<a href="https://github.com/Ghy0501/MCITlib/blob/main/THIRD_PARTY_NOTICES.md" target="_blank" rel="noreferrer">THIRD_PARTY_NOTICES.md</a>). All MCITlib-authored source files carry SPDX headers; bundled third-party components retain original licenses (Apache-2.0 for LLaVA, PEFT, and CoIN, plus Video-LLaVA and VideoLLaMA2 source recipes; MIT for InternVL/InternViT, SEFE, and PRISM/SAME), while O-LoRA (upstream MIT), DGG, Octopus, PCLR, and SiGMA are implemented within MCITlib without redistributing upstream source files (<a :href="withBase('/guide/same_sigma_provenance.html')">provenance notes</a>).
        </p>
      </div>
    </section>
  </div>
</template>

<style scoped>
.hero-box {
  padding: 2.25rem 2rem;
  border-radius: 16px;
  background: linear-gradient(155deg, var(--mcit-blue-bg) 0%, var(--mcit-surface) 58%, var(--mcit-amber-bg) 100%);
  border: 1px solid var(--mcit-border);
}

.hero-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin-bottom: 1rem;
}

.hero-title {
  margin: 0;
  font-size: clamp(1.85rem, 3.2vw, 2.55rem);
  font-weight: 800;
  line-height: 1.18;
  letter-spacing: -0.025em;
  color: var(--mcit-navy);
}

.hero-subtitle {
  margin: 0.95rem 0 1.1rem;
  font-size: 1.05rem;
  line-height: 1.62;
  color: var(--vp-c-text-1);
  max-width: 860px;
}

.hero-authors {
  display: flex;
  flex-wrap: wrap;
  gap: 0.25rem 0.45rem;
  font-size: 0.94rem;
  font-weight: 600;
  color: var(--vp-c-text-1);
}

.author-chip sup {
  color: var(--vp-c-brand-1);
  font-weight: 600;
  margin-left: 1px;
}

.affil-toggle-row {
  margin-top: 0.5rem;
}

.affil-toggle {
  border: none;
  background: transparent;
  padding: 0;
  font-size: 0.84rem;
  color: var(--vp-c-brand-1);
  font-weight: 600;
  cursor: pointer;
}

.affil-toggle:hover {
  text-decoration: underline;
}

.affil-list {
  margin: 0.6rem 0 0;
  padding-left: 1.1rem;
  font-size: 0.83rem;
  color: var(--mcit-text-muted);
  line-height: 1.5;
  list-style: none;
}

.hero-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 0.6rem;
  margin-top: 1.45rem;
}

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.85rem;
  margin-top: 1.65rem;
}

.kpi-card {
  background: var(--mcit-surface);
  border: 1px solid var(--mcit-border);
  border-radius: 12px;
  padding: 0.95rem 1rem;
}

.kpi-value {
  font-size: 1.55rem;
  font-weight: 800;
  color: var(--vp-c-brand-1);
  line-height: 1.1;
}

.kpi-label {
  margin-top: 0.35rem;
  font-size: 0.86rem;
  font-weight: 700;
  color: var(--vp-c-text-1);
}

.kpi-meta {
  margin-top: 0.2rem;
  font-size: 0.77rem;
  color: var(--mcit-text-muted);
}

.highlight-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.9rem;
  margin-top: 1rem;
}

.highlight-card {
  text-decoration: none !important;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 0.45rem;
}

.highlight-title {
  margin: 0.2rem 0 0;
  font-size: 1rem;
  font-weight: 700;
  color: var(--vp-c-text-1);
}

.highlight-desc {
  margin: 0;
  font-size: 0.85rem;
  line-height: 1.52;
  color: var(--mcit-text-muted);
}

.row-ours td {
  background: var(--mcit-blue-bg);
  font-weight: 600;
}

.row-ref {
  font-weight: 400;
  color: var(--mcit-text-muted);
  font-size: 0.82rem;
}

.mark-yes {
  color: var(--mcit-green);
  font-weight: 700;
}

.mark-no {
  color: var(--mcit-text-muted);
  opacity: 0.75;
}

.split-grid {
  display: grid;
  grid-template-columns: 1.15fr 0.85fr;
  gap: 1.1rem;
}

.terminal-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 0.75rem;
  margin-bottom: 0.75rem;
}

.card-h2 {
  margin: 0.45rem 0 0;
  font-size: 1.2rem;
  font-weight: 700;
  color: var(--vp-c-text-1);
}

.card-copy {
  margin: 0.65rem 0 0;
  font-size: 0.9rem;
  line-height: 1.6;
  color: var(--mcit-text-muted);
}

.cli-pre {
  margin: 0;
  padding: 0.95rem 1.05rem;
  border-radius: 10px;
  background: #0f172a;
  color: #e2e8f0;
  font-size: 0.79rem;
  line-height: 1.58;
  overflow-x: auto;
}

.bib-pre {
  margin: 0;
  padding: 0.95rem 1.05rem;
  border-radius: 10px;
  background: var(--mcit-surface-alt);
  border: 1px solid var(--mcit-border);
  color: var(--vp-c-text-1);
  font-size: 0.81rem;
  line-height: 1.55;
  overflow-x: auto;
}

.sync-status-box {
  margin-top: 1rem;
  padding: 0.8rem 0.95rem;
  border-radius: 10px;
  background: var(--mcit-surface-alt);
  border: 1px dashed var(--mcit-border);
}

.sync-status-metric {
  font-size: 0.9rem;
  color: var(--vp-c-text-1);
}

.sync-status-note {
  margin-top: 0.25rem;
  font-size: 0.8rem;
  line-height: 1.45;
  color: var(--mcit-text-muted);
}

.card-footer-links {
  display: flex;
  flex-wrap: wrap;
  gap: 0.55rem;
  margin-top: 1rem;
}

.license-note {
  margin: 0.85rem 0 0;
  font-size: 0.86rem;
  color: var(--mcit-text-muted);
}

.compare-footnote {
  margin: 0.65rem 0 0;
  font-size: 0.79rem;
  color: var(--mcit-text-muted);
  line-height: 1.5;
}

@media (max-width: 960px) {
  .kpi-grid,
  .highlight-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }

  .split-grid {
    grid-template-columns: 1fr;
  }
}

@media (max-width: 600px) {
  .hero-box {
    padding: 1.5rem 1.15rem;
  }

  .kpi-grid,
  .highlight-grid {
    grid-template-columns: 1fr;
  }
}
</style>
