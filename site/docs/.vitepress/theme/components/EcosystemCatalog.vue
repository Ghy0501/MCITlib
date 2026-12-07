<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2025-2026 MCITlib authors -->
<script setup lang="ts">
import { computed, ref } from 'vue'
import { withBase } from 'vitepress'
import catalog from '../../data/catalog.json'

const selectedCategory = ref<string>('All')
const selectedEnv = ref<string>('All')
const search = ref<string>('')
const copiedId = ref<string | null>(null)

const envOptions = computed(() => ['All', ...new Set(catalog.methods.map((m) => m.envProfile))])

const filteredMethods = computed(() => {
  const q = search.value.trim().toLowerCase()
  return catalog.methods
    .filter((m) => selectedCategory.value === 'All' || m.category === selectedCategory.value)
    .filter((m) => selectedEnv.value === 'All' || m.envProfile === selectedEnv.value)
    .filter(
      (m) =>
        !q ||
        m.name.toLowerCase().includes(q) ||
        m.id.toLowerCase().includes(q) ||
        m.citation.toLowerCase().includes(q)
    )
})

function catPillClass(category: string): string {
  if (category.startsWith('Direct')) return 'mcit-pill mcit-pill--slate'
  if (category.startsWith('Gradient')) return 'mcit-pill mcit-pill--blue'
  if (category.startsWith('MoE')) return 'mcit-pill mcit-pill--amber'
  return 'mcit-pill mcit-pill--green'
}

async function copyFlag(id: string) {
  try {
    await navigator.clipboard.writeText(`--method ${id}`)
  } catch {
    // ignore clipboard errors
  }
  copiedId.value = id
  setTimeout(() => { copiedId.value = null }, 1400)
}
</script>

<template>
  <div class="mcit-page">
    <header>
      <span class="mcit-pill mcit-pill--amber">v4.0.0 Supported Ecosystem</span>
      <h1 class="eco-title">Methods, Backbones &amp; Benchmarks</h1>
      <p class="eco-sub">
        All <strong>17 continual learning methods</strong>, <strong>4 image and video MLLM backbones</strong>, <strong>4 MCIT benchmarks</strong>, and <strong>2 general evaluation suites</strong> (4 image + 5 video benchmarks) registered in <code class="mcit-code-inline">mcitlib list</code>.
      </p>
    </header>

    <!-- Backbones & Benchmarks Overview -->
    <section class="mcit-section">
      <div class="mcit-section-head">
        <div>
          <h2 class="mcit-section-title">Multimodal Backbones (4)</h2>
          <p class="mcit-section-sub">Image and video adapters share a single CLI workflow across isolated runtime dependencies.</p>
        </div>
      </div>
      <div class="grid-4">
        <div v-for="bb in catalog.backbones" :key="bb.id" class="mcit-card eco-card">
          <div class="eco-card-top">
            <span :class="bb.modality === 'Image' ? 'mcit-pill mcit-pill--blue' : 'mcit-pill mcit-pill--green'">
              {{ bb.modality }}
            </span>
            <code class="mcit-code-inline">--backbone {{ bb.id }}</code>
          </div>
          <h3 class="eco-card-title">{{ bb.name }}</h3>
          <p class="eco-card-desc">{{ bb.notes }}</p>
          <div class="eco-tags">
            <span v-for="bm in bb.benchmarks" :key="bm" class="mini-tag">{{ bm }}</span>
          </div>
          <a class="eco-ext-link" :href="bb.paperUrl" target="_blank" rel="noreferrer">Upstream Repo / Paper ↗</a>
        </div>
      </div>
    </section>

    <section class="mcit-section">
      <div class="mcit-section-head">
        <div>
          <h2 class="mcit-section-title">Benchmarks &amp; General Suites (4 + 2)</h2>
          <p class="mcit-section-sub">Ordered continual task sequences and zero-shot image and video general-capability suites.</p>
        </div>
      </div>
      <div class="grid-3">
        <div v-for="bm in catalog.benchmarks" :key="bm.id" class="mcit-card eco-card">
          <div class="eco-card-top">
            <span :class="bm.type === 'general' ? 'mcit-pill mcit-pill--slate' : 'mcit-pill mcit-pill--green'">
              {{ bm.modality }} · {{ bm.tasks.length }} {{ bm.type === 'general' ? 'benchmarks' : 'tasks' }}
            </span>
            <code class="mcit-code-inline">--benchmark {{ bm.id }}</code>
          </div>
          <h3 class="eco-card-title">{{ bm.name }}</h3>
          <p class="eco-card-desc">{{ bm.description }}</p>
          <div class="eco-tags">
            <span v-for="task in bm.tasks" :key="task" class="mini-tag">{{ task }}</span>
          </div>
          <div class="eco-card-foot">
            <span class="eco-cite">{{ bm.citation }}</span>
            <a v-if="bm.paperUrl" class="eco-ext-link" :href="bm.paperUrl" target="_blank" rel="noreferrer">arXiv ↗</a>
          </div>
        </div>
      </div>
    </section>

    <!-- 17 Methods Filterable Directory -->
    <section class="mcit-section">
      <div class="mcit-section-head">
        <div>
          <h2 class="mcit-section-title">Continual Learning Methods ({{ filteredMethods.length }} / {{ catalog.methods.length }})</h2>
          <p class="mcit-section-sub">Every method supports LLaVA-1.5-7B, InternVL-Chat-7B, Video-LLaVA-7B, and VideoLLaMA2-7B.</p>
        </div>
      </div>

      <div class="filter-bar">
        <div class="filter-chips">
          <button
            v-for="cat in ['All', ...catalog.methodCategories]"
            :key="cat"
            type="button"
            class="chip-btn"
            :class="{ 'is-selected': selectedCategory === cat }"
            @click="selectedCategory = cat"
          >
            {{ cat }}
          </button>
        </div>
        <div class="filter-right">
          <select v-model="selectedEnv" class="env-select" aria-label="Filter by environment profile">
            <option v-for="env in envOptions" :key="env" :value="env">
              {{ env === 'All' ? 'All Env Profiles' : env }}
            </option>
          </select>
          <input v-model="search" type="search" class="search-input" placeholder="Search methods..." aria-label="Search methods" />
        </div>
      </div>

      <div class="mcit-table-wrap">
        <table class="mcit-table">
          <thead>
            <tr>
              <th>Method</th>
              <th>CLI Flag</th>
              <th>Mechanism Group</th>
              <th>Env Profile</th>
              <th>Reference</th>
              <th>Provenance</th>
              <th>Links</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="m in filteredMethods" :key="m.id">
              <td><strong>{{ m.name }}</strong></td>
              <td>
                <button type="button" class="copy-flag-btn" @click="copyFlag(m.id)">
                  <code class="mcit-code-inline">{{ copiedId === m.id ? 'Copied!' : `--method ${m.id}` }}</code>
                </button>
              </td>
              <td><span :class="catPillClass(m.category)">{{ m.category }}</span></td>
              <td><code class="mcit-code-inline">{{ m.envProfile }}</code></td>
              <td>{{ m.citation }} ({{ m.venue }})</td>
              <td><span class="prov-text">{{ m.provenance }}</span></td>
              <td class="actions-cell">
                <div class="link-row">
                  <a :href="withBase(m.docLink)" class="mcit-btn mcit-btn--sm">Guide</a>
                  <a v-if="m.paperUrl" :href="m.paperUrl" target="_blank" rel="noreferrer" class="mcit-btn mcit-btn--sm">Paper ↗</a>
                </div>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </div>
</template>

<style scoped>
.eco-title {
  margin: 0.55rem 0 0;
  font-size: 2rem;
  font-weight: 800;
  color: var(--mcit-navy);
}

.eco-sub {
  margin: 0.55rem 0 0;
  font-size: 0.96rem;
  color: var(--mcit-text-muted);
  max-width: 720px;
}

.grid-4 {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.9rem;
}

.grid-3 {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.9rem;
}

.eco-card {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}

.eco-card-top {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.4rem;
}

.eco-card-title {
  margin: 0.15rem 0 0;
  font-size: 1.05rem;
  font-weight: 700;
  color: var(--vp-c-text-1);
}

.eco-card-desc {
  margin: 0;
  font-size: 0.84rem;
  line-height: 1.5;
  color: var(--mcit-text-muted);
}

.eco-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
  margin-top: auto;
  padding-top: 0.3rem;
}

.mini-tag {
  font-family: var(--vp-font-family-mono);
  font-size: 0.72rem;
  padding: 0.12rem 0.42rem;
  border-radius: 4px;
  background: var(--mcit-surface-alt);
  border: 1px solid var(--mcit-border);
  color: var(--vp-c-text-1);
}

.eco-card-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding-top: 0.4rem;
}

.eco-cite,
.prov-text {
  font-size: 0.79rem;
  color: var(--mcit-text-muted);
}

.eco-ext-link {
  font-size: 0.8rem;
  font-weight: 600;
  color: var(--vp-c-brand-1);
}

.filter-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  margin-bottom: 1rem;
}

.filter-chips,
.filter-right {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  align-items: center;
}

.chip-btn {
  padding: 0.36rem 0.75rem;
  border-radius: 999px;
  border: 1px solid var(--mcit-border);
  background: var(--mcit-surface);
  color: var(--vp-c-text-1);
  font-size: 0.8rem;
  font-weight: 600;
  cursor: pointer;
}

.chip-btn.is-selected {
  background: var(--vp-c-brand-3);
  border-color: var(--vp-c-brand-3);
  color: #ffffff;
}

.env-select,
.search-input {
  padding: 0.42rem 0.72rem;
  border-radius: 8px;
  border: 1px solid var(--mcit-border);
  background: var(--mcit-surface);
  color: var(--vp-c-text-1);
  font-size: 0.84rem;
}

.copy-flag-btn {
  border: none;
  background: transparent;
  padding: 0;
  cursor: pointer;
}

.link-row {
  display: flex;
  gap: 0.4rem;
}

@media (max-width: 1024px) {
  .grid-4 {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .grid-3 {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 640px) {
  .grid-4,
  .grid-3 {
    grid-template-columns: 1fr;
  }
}
</style>
