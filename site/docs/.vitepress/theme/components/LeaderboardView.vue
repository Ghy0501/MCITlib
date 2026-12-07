<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { withBase } from 'vitepress'
import catalog from '../../data/catalog.json'
import results from '../../data/results.json'

type StatusType = 'pending' | 'running' | 'completed' | 'failed' | 'blocked'

interface McitEntry {
  status: StatusType
  metrics: { mft: number | null; mfn: number | null; maa: number | null; bwt: number | null }
  matrix: (number | null)[][] | null
  provenance: Record<string, string | null> | null
}

interface GeneralEntry {
  status: StatusType
  metrics: { pope: number | null; mme: number | null; mmbench: number | null; seed_bench: number | null; avg: number | null }
  provenance: Record<string, string | null> | null
}

interface GeneralVideoEntry {
  status: StatusType
  metrics: {
    mvbench: number | null
    nextqa: number | null
    longvideobench: number | null
    mmbench_video: number | null
    mmvu: number | null
    avg: number | null
  }
  provenance: Record<string, string | null> | null
}

const selectedBackbone = ref<string>('llava')
const selectedBenchmark = ref<string>('ucit')
const selectedCategory = ref<string>('All')
const searchQuery = ref<string>('')
const sortKey = ref<string>('mfn')
const sortDir = ref<'asc' | 'desc'>('desc')
const expandedMethod = ref<string | null>(null)
const copiedCmd = ref<string | null>(null)

const activeBackboneObj = computed(
  () => catalog.backbones.find((b) => b.id === selectedBackbone.value) ?? catalog.backbones[0]
)

const availableBenchmarks = computed(() =>
  catalog.benchmarks.filter((bm) => activeBackboneObj.value.benchmarks.includes(bm.id))
)

const activeBenchmarkObj = computed(
  () => catalog.benchmarks.find((bm) => bm.id === selectedBenchmark.value) ?? availableBenchmarks.value[0]
)

const isGeneralImage = computed(() => selectedBenchmark.value === 'general')
const isGeneralVideo = computed(() => selectedBenchmark.value === 'general_video')
const isGeneral = computed(() => isGeneralImage.value || isGeneralVideo.value)

watch(selectedBackbone, () => {
  const allowed = activeBackboneObj.value.benchmarks
  if (!allowed.includes(selectedBenchmark.value)) {
    selectedBenchmark.value = allowed[0]
  }
  expandedMethod.value = null
})

watch(selectedBenchmark, () => {
  sortKey.value = isGeneral.value ? 'avg' : 'mfn'
  sortDir.value = 'desc'
  expandedMethod.value = null
})

const rawEntries = computed(() => {
  const all = results.entries as Record<string, Record<string, Record<string, McitEntry | GeneralEntry | GeneralVideoEntry>>>
  return all[selectedBackbone.value]?.[selectedBenchmark.value] ?? {}
})

const publishedCount = computed(() =>
  Object.values(rawEntries.value).filter((entry) => entry.status === 'completed').length
)

const categoryOptions = computed(() => ['All', ...catalog.methodCategories])

const rows = computed(() => {
  const query = searchQuery.value.trim().toLowerCase()
  const filtered = catalog.methods
    .filter((m) => selectedCategory.value === 'All' || m.category === selectedCategory.value)
    .filter(
      (m) =>
        !query ||
        m.name.toLowerCase().includes(query) ||
        m.id.toLowerCase().includes(query) ||
        m.citation.toLowerCase().includes(query)
    )
    .map((method) => {
      const entry = rawEntries.value[method.id]
      return {
        method,
        entry
      }
    })

  return filtered.sort((a, b) => {
    const aMetrics = (a.entry?.metrics ?? {}) as Record<string, number | null>
    const bMetrics = (b.entry?.metrics ?? {}) as Record<string, number | null>
    const av = aMetrics[sortKey.value]
    const bv = bMetrics[sortKey.value]

    if (av == null && bv == null) return 0
    if (av == null) return 1
    if (bv == null) return -1
    return sortDir.value === 'desc' ? bv - av : av - bv
  })
})

const bestByKey = computed(() => {
  const keys = isGeneralImage.value
    ? ['pope', 'mme', 'mmbench', 'seed_bench', 'avg']
    : isGeneralVideo.value
      ? ['mvbench', 'nextqa', 'longvideobench', 'mmbench_video', 'mmvu', 'avg']
      : ['mft', 'mfn', 'maa', 'bwt']
  const best: Record<string, number | null> = {}
  for (const key of keys) {
    const vals = rows.value
      .map((r) => ((r.entry?.metrics ?? {}) as Record<string, number | null>)[key])
      .filter((v): v is number => typeof v === 'number')
    best[key] = vals.length > 0 ? Math.max(...vals) : null
  }
  return best
})

const dualAxisPoints = computed(() => {
  const all = results.entries as Record<string, Record<string, Record<string, McitEntry | GeneralEntry | GeneralVideoEntry>>>
  const isVideo = activeBackboneObj.value.modality === 'Video'
  const mcitBench = isVideo ? 'cl_vista' : isGeneral.value ? 'mllm_dcl' : selectedBenchmark.value
  const genBench = isVideo ? 'general_video' : 'general'
  const mcitBucket = all[selectedBackbone.value]?.[mcitBench] ?? {}
  const genBucket = all[selectedBackbone.value]?.[genBench] ?? {}
  const pts: { id: string; name: string; x: number; y: number }[] = []
  for (const method of catalog.methods) {
    const mEntry = mcitBucket[method.id] as McitEntry | undefined
    const gEntry = genBucket[method.id] as (GeneralEntry | GeneralVideoEntry) | undefined
    if (
      mEntry?.status === 'completed' &&
      gEntry?.status === 'completed' &&
      typeof mEntry.metrics?.mfn === 'number' &&
      typeof gEntry.metrics?.avg === 'number'
    ) {
      pts.push({
        id: method.id,
        name: method.name,
        x: mEntry.metrics.mfn,
        y: gEntry.metrics.avg
      })
    }
  }
  return pts
})

function toggleSort(key: string) {
  if (sortKey.value === key) {
    sortDir.value = sortDir.value === 'desc' ? 'asc' : 'desc'
  } else {
    sortKey.value = key
    sortDir.value = 'desc'
  }
}

function formatMetric(val: number | null | undefined): string {
  return typeof val === 'number' ? val.toFixed(2) : '—'
}

function isBest(key: string, val: number | null | undefined): boolean {
  return typeof val === 'number' && bestByKey.value[key] === val
}

function statusLabel(status: StatusType | undefined): string {
  switch (status) {
    case 'completed':
      return 'Verified'
    case 'running':
      return 'Running'
    case 'failed':
      return 'Failed'
    case 'blocked':
      return 'Blocked'
    default:
      return 'Pending'
  }
}

function statusPillClass(status: StatusType | undefined): string {
  if (status === 'completed') return 'mcit-pill mcit-pill--green'
  if (status === 'running') return 'mcit-pill mcit-pill--amber'
  return 'mcit-pill mcit-pill--slate'
}

function cellBgStyle(val: number | null | undefined): Record<string, string> {
  if (typeof val !== 'number') return {}
  const alpha = Math.max(0.08, Math.min(0.45, (val / 100) * 0.45))
  return { backgroundColor: `rgba(59, 115, 185, ${alpha.toFixed(2)})` }
}

function reproCommand(methodId: string): string {
  const b = selectedBackbone.value
  const bm = selectedBenchmark.value
  if (bm === 'general') {
    return `mcitlib eval --backbone ${b} --method ${methodId} --benchmark general --paths configs/paths.yaml --gpus 0,1`
  }
  if (bm === 'general_video') {
    return `mcitlib eval --backbone ${b} --method ${methodId} --benchmark general_video --video-node configs/video-node.json --gpus 0,1`
  }
  if (bm === 'cl_vista') {
    return `mcitlib train --backbone ${b} --method ${methodId} --benchmark cl_vista --video-node configs/video-node.json --gpus 0,1 --resume`
  }
  return `mcitlib train --backbone ${b} --method ${methodId} --benchmark ${bm} --paths configs/paths.yaml --gpus 0,1 --resume && mcitlib metrics --backbone ${b} --method ${methodId} --benchmark ${bm} --paths configs/paths.yaml`
}

async function copyCommand(methodId: string) {
  const cmd = reproCommand(methodId)
  try {
    await navigator.clipboard.writeText(cmd)
  } catch {
    // ignore clipboard restrictions in headless contexts
  }
  copiedCmd.value = methodId
  setTimeout(() => { copiedCmd.value = null }, 1500)
}
</script>

<template>
  <div class="mcit-page">
    <header class="lb-head">
      <div>
        <span class="mcit-pill mcit-pill--blue">Dual-Axis Benchmark Leaderboard</span>
        <h1 class="lb-title">MCITlib Interactive Leaderboard</h1>
        <p class="lb-sub">
          Compare all <strong>17 continual learning methods</strong> across 4 MLLM backbones, 4 continual learning benchmarks, and 2 general evaluation suites (image &amp; video). Click column headers to sort or open any MCIT row to inspect its N × N lower-triangular matrix.
        </p>
      </div>
      <div class="lb-progress-card">
        <div class="lb-progress-num">{{ publishedCount }} / {{ catalog.methods.length }}</div>
        <div class="lb-progress-label">Methods published in active slice</div>
        <div class="lb-progress-meta">
          {{ results.updated_at ? `Last synced: ${results.updated_at}` : 'Schema v1.0 · Synced from report.json' }}
        </div>
      </div>
    </header>

    <!-- Controls -->
    <section class="controls-card">
      <div class="control-row">
        <span class="control-label">Backbone</span>
        <div class="control-pills">
          <button
            v-for="bb in catalog.backbones"
            :key="bb.id"
            type="button"
            class="seg-btn"
            :class="{ 'is-selected': selectedBackbone === bb.id }"
            @click="selectedBackbone = bb.id"
          >
            <span>{{ bb.name }}</span>
            <span class="seg-tag">{{ bb.modality }}</span>
          </button>
        </div>
      </div>

      <div class="control-row">
        <span class="control-label">Benchmark</span>
        <div class="control-pills">
          <button
            v-for="bm in availableBenchmarks"
            :key="bm.id"
            type="button"
            class="seg-btn"
            :class="{ 'is-selected': selectedBenchmark === bm.id }"
            @click="selectedBenchmark = bm.id"
          >
            <span>{{ bm.name }}</span>
            <span class="seg-tag">{{ bm.tasks.length }} {{ bm.type === 'general' ? 'benchmarks' : 'tasks' }}</span>
          </button>
        </div>
      </div>

      <div class="control-row control-row--wrap">
        <div class="control-group">
          <span class="control-label">Mechanism</span>
          <div class="control-pills">
            <button
              v-for="cat in categoryOptions"
              :key="cat"
              type="button"
              class="chip-btn"
              :class="{ 'is-selected': selectedCategory === cat }"
              @click="selectedCategory = cat"
            >
              {{ cat }}
            </button>
          </div>
        </div>
        <input
          v-model="searchQuery"
          type="search"
          class="search-input"
          placeholder="Filter method name or CLI ID..."
          aria-label="Filter method name or CLI ID"
        />
      </div>

      <div class="task-sequence-bar">
        <strong>{{ activeBenchmarkObj.name }} Sequence ({{ activeBenchmarkObj.tasks.length }}):</strong>
        <span class="task-seq-items">{{ activeBenchmarkObj.tasks.join(' → ') }}</span>
      </div>
    </section>

    <!-- Table -->
    <section class="mcit-section">
      <div class="mcit-table-wrap">
        <table class="mcit-table lb-table" :class="{ 'lb-table--dense': isGeneralVideo }">
          <thead>
            <tr>
              <th>Method</th>
              <th>CLI ID</th>
              <th>Mechanism</th>
              <th>Env Profile</th>

              <template v-if="!isGeneral">
                <th class="mcit-num sortable" @click="toggleSort('mft')">
                  MFT ↑ <span v-if="sortKey === 'mft'">{{ sortDir === 'desc' ? '▼' : '▲' }}</span>
                </th>
                <th class="mcit-num sortable" @click="toggleSort('mfn')">
                  MFN ↑ <span v-if="sortKey === 'mfn'">{{ sortDir === 'desc' ? '▼' : '▲' }}</span>
                </th>
                <th class="mcit-num sortable" @click="toggleSort('maa')">
                  MAA ↑ <span v-if="sortKey === 'maa'">{{ sortDir === 'desc' ? '▼' : '▲' }}</span>
                </th>
                <th class="mcit-num sortable" @click="toggleSort('bwt')">
                  BWT ↑ <span v-if="sortKey === 'bwt'">{{ sortDir === 'desc' ? '▼' : '▲' }}</span>
                </th>
              </template>

              <template v-else-if="isGeneralImage">
                <th class="mcit-num sortable" @click="toggleSort('pope')">POPE ↑</th>
                <th class="mcit-num sortable" @click="toggleSort('mme')">MME ↑</th>
                <th class="mcit-num sortable" @click="toggleSort('mmbench')">MMBench ↑</th>
                <th class="mcit-num sortable" @click="toggleSort('seed_bench')">SEED ↑</th>
                <th class="mcit-num sortable" @click="toggleSort('avg')">Avg ↑</th>
              </template>

              <template v-else>
                <th class="mcit-num sortable" @click="toggleSort('mvbench')">MVBench ↑</th>
                <th class="mcit-num sortable" @click="toggleSort('nextqa')">NExT-QA ↑</th>
                <th class="mcit-num sortable" @click="toggleSort('longvideobench')">LVB ↑</th>
                <th class="mcit-num sortable" @click="toggleSort('mmbench_video')">MMB-V ↑</th>
                <th class="mcit-num sortable" @click="toggleSort('mmvu')">MMVU ↑</th>
                <th class="mcit-num sortable" @click="toggleSort('avg')">Avg ↑</th>
              </template>

              <th>Status</th>
              <th>Details</th>
            </tr>
          </thead>

          <tbody>
            <template v-for="{ method, entry } in rows" :key="method.id">
              <tr :class="{ 'is-expanded': expandedMethod === method.id }">
                <td>
                  <div class="method-cell">
                    <strong>{{ method.name }}</strong>
                    <span class="method-cite">{{ method.citation }}</span>
                  </div>
                </td>
                <td><code class="mcit-code-inline">{{ method.id }}</code></td>
                <td><span class="cat-text">{{ method.category }}</span></td>
                <td><code class="mcit-code-inline" :title="method.envProfile">{{ method.envProfile.replace('envs/', '').replace('.txt', '') }}</code></td>

                <template v-if="!isGeneral">
                  <td class="mcit-num" :class="{ 'cell-best': isBest('mft', (entry as McitEntry)?.metrics?.mft) }">
                    {{ formatMetric((entry as McitEntry)?.metrics?.mft) }}
                  </td>
                  <td class="mcit-num" :class="{ 'cell-best': isBest('mfn', (entry as McitEntry)?.metrics?.mfn) }">
                    {{ formatMetric((entry as McitEntry)?.metrics?.mfn) }}
                  </td>
                  <td class="mcit-num" :class="{ 'cell-best': isBest('maa', (entry as McitEntry)?.metrics?.maa) }">
                    {{ formatMetric((entry as McitEntry)?.metrics?.maa) }}
                  </td>
                  <td class="mcit-num" :class="{ 'cell-best': isBest('bwt', (entry as McitEntry)?.metrics?.bwt) }">
                    {{ formatMetric((entry as McitEntry)?.metrics?.bwt) }}
                  </td>
                </template>

                <template v-else-if="isGeneralImage">
                  <td class="mcit-num" :class="{ 'cell-best': isBest('pope', (entry as GeneralEntry)?.metrics?.pope) }">
                    {{ formatMetric((entry as GeneralEntry)?.metrics?.pope) }}
                  </td>
                  <td class="mcit-num" :class="{ 'cell-best': isBest('mme', (entry as GeneralEntry)?.metrics?.mme) }">
                    {{ formatMetric((entry as GeneralEntry)?.metrics?.mme) }}
                  </td>
                  <td class="mcit-num" :class="{ 'cell-best': isBest('mmbench', (entry as GeneralEntry)?.metrics?.mmbench) }">
                    {{ formatMetric((entry as GeneralEntry)?.metrics?.mmbench) }}
                  </td>
                  <td class="mcit-num" :class="{ 'cell-best': isBest('seed_bench', (entry as GeneralEntry)?.metrics?.seed_bench) }">
                    {{ formatMetric((entry as GeneralEntry)?.metrics?.seed_bench) }}
                  </td>
                  <td class="mcit-num" :class="{ 'cell-best': isBest('avg', (entry as GeneralEntry)?.metrics?.avg) }">
                    {{ formatMetric((entry as GeneralEntry)?.metrics?.avg) }}
                  </td>
                </template>

                <template v-else>
                  <td class="mcit-num" :class="{ 'cell-best': isBest('mvbench', (entry as GeneralVideoEntry)?.metrics?.mvbench) }">
                    {{ formatMetric((entry as GeneralVideoEntry)?.metrics?.mvbench) }}
                  </td>
                  <td class="mcit-num" :class="{ 'cell-best': isBest('nextqa', (entry as GeneralVideoEntry)?.metrics?.nextqa) }">
                    {{ formatMetric((entry as GeneralVideoEntry)?.metrics?.nextqa) }}
                  </td>
                  <td class="mcit-num" :class="{ 'cell-best': isBest('longvideobench', (entry as GeneralVideoEntry)?.metrics?.longvideobench) }">
                    {{ formatMetric((entry as GeneralVideoEntry)?.metrics?.longvideobench) }}
                  </td>
                  <td class="mcit-num" :class="{ 'cell-best': isBest('mmbench_video', (entry as GeneralVideoEntry)?.metrics?.mmbench_video) }">
                    {{ formatMetric((entry as GeneralVideoEntry)?.metrics?.mmbench_video) }}
                  </td>
                  <td class="mcit-num" :class="{ 'cell-best': isBest('mmvu', (entry as GeneralVideoEntry)?.metrics?.mmvu) }">
                    {{ formatMetric((entry as GeneralVideoEntry)?.metrics?.mmvu) }}
                  </td>
                  <td class="mcit-num" :class="{ 'cell-best': isBest('avg', (entry as GeneralVideoEntry)?.metrics?.avg) }">
                    {{ formatMetric((entry as GeneralVideoEntry)?.metrics?.avg) }}
                  </td>
                </template>

                <td>
                  <span :class="statusPillClass(entry?.status)">{{ statusLabel(entry?.status) }}</span>
                </td>

                <td>
                  <button
                    type="button"
                    class="mcit-btn mcit-btn--sm"
                    @click="expandedMethod = expandedMethod === method.id ? null : method.id"
                  >
                    {{ expandedMethod === method.id ? 'Hide' : isGeneral ? 'CLI' : 'Matrix' }}
                  </button>
                </td>
              </tr>

              <tr v-if="expandedMethod === method.id" class="drawer-row">
                <td :colspan="isGeneralVideo ? 12 : isGeneralImage ? 11 : 10">
                  <div class="drawer-panel">
                    <div class="drawer-head">
                      <div>
                        <strong>{{ method.name }} on {{ activeBackboneObj.name }} · {{ activeBenchmarkObj.name }}</strong>
                        <span class="drawer-meta">Provenance: {{ method.provenance }}</span>
                      </div>
                      <div class="drawer-actions">
                        <button type="button" class="mcit-btn mcit-btn--sm" @click="copyCommand(method.id)">
                          {{ copiedCmd === method.id ? 'Command Copied!' : 'Copy CLI Command' }}
                        </button>
                        <a class="mcit-btn mcit-btn--sm" :href="withBase(method.docLink)">Method Docs →</a>
                      </div>
                    </div>

                    <div class="repro-cmd-box">
                      <code>{{ reproCommand(method.id) }}</code>
                    </div>

                    <div v-if="!isGeneral" class="matrix-wrap">
                      <div class="matrix-caption">
                        Lower-Triangular Task Accuracy Matrix (row i = after training task i, column j = evaluated on task j)
                      </div>
                      <table class="matrix-grid">
                        <thead>
                          <tr>
                            <th>Stage \ Eval</th>
                            <th v-for="task in activeBenchmarkObj.tasks" :key="task">{{ task }}</th>
                          </tr>
                        </thead>
                        <tbody>
                          <tr v-for="(stageTask, rIdx) in activeBenchmarkObj.tasks" :key="stageTask">
                            <th>T{{ rIdx + 1 }}: {{ stageTask }}</th>
                            <td
                              v-for="(evalTask, cIdx) in activeBenchmarkObj.tasks"
                              :key="evalTask"
                              :class="{ 'matrix-upper': cIdx > rIdx }"
                              :style="cIdx <= rIdx ? cellBgStyle((entry as McitEntry)?.matrix?.[rIdx]?.[cIdx]) : {}"
                            >
                              <template v-if="cIdx > rIdx">·</template>
                              <template v-else-if="typeof (entry as McitEntry)?.matrix?.[rIdx]?.[cIdx] === 'number'">
                                {{ ((entry as McitEntry).matrix![rIdx][cIdx] as number).toFixed(1) }}
                              </template>
                              <template v-else>—</template>
                            </td>
                          </tr>
                        </tbody>
                      </table>
                    </div>
                  </div>
                </td>
              </tr>
            </template>
          </tbody>
        </table>
      </div>
    </section>

    <!-- Dual-Axis Scatter -->
    <section class="mcit-section">
      <div class="mcit-card">
        <div class="mcit-section-head">
          <div>
            <span class="mcit-pill mcit-pill--green">Dual-Axis Trade-off</span>
            <h2 class="card-h2">Continual Learning (MFN) vs. General Retention ({{ activeBackboneObj.name }})</h2>
            <p class="card-sub">
              Plotted automatically when both MCIT and General Suite runs are synced in <code class="mcit-code-inline">results.json</code>.
            </p>
          </div>
        </div>

        <svg class="tradeoff-svg" viewBox="0 0 760 240" role="img" aria-label="Dual-axis continual learning versus general retention chart">
          <rect x="65" y="18" width="665" height="175" rx="6" class="plot-bg" />
          <line x1="65" y1="62" x2="730" y2="62" class="plot-grid" />
          <line x1="65" y1="106" x2="730" y2="106" class="plot-grid" />
          <line x1="65" y1="150" x2="730" y2="150" class="plot-grid" />
          <line x1="231" y1="18" x2="231" y2="193" class="plot-grid" />
          <line x1="397" y1="18" x2="397" y2="193" class="plot-grid" />
          <line x1="564" y1="18" x2="564" y2="193" class="plot-grid" />

          <text x="398" y="224" text-anchor="middle" class="plot-axis">MCIT Mean Final Accuracy (MFN ↑)</text>
          <text x="20" y="108" text-anchor="middle" transform="rotate(-90 20 108)" class="plot-axis">General Avg ↑</text>

          <g v-if="dualAxisPoints.length === 0">
            <text x="398" y="102" text-anchor="middle" class="plot-empty-title">Awaiting Dual-Axis Experiment Sync</text>
            <text x="398" y="124" text-anchor="middle" class="plot-empty-sub">
              Run sync_results.py with MCIT report.json and General Suite results to populate trade-off coordinates.
            </text>
          </g>

          <g v-for="pt in dualAxisPoints" :key="pt.id">
            <circle
              :cx="65 + (Math.max(0, Math.min(100, pt.x)) / 100) * 665"
              :cy="193 - (Math.max(0, Math.min(100, pt.y)) / 100) * 175"
              r="6"
              class="plot-dot"
            >
              <title>{{ pt.name }}: MFN {{ pt.x.toFixed(2) }}, General {{ pt.y.toFixed(2) }}</title>
            </circle>
            <text
              :x="65 + (Math.max(0, Math.min(100, pt.x)) / 100) * 665 + 9"
              :y="193 - (Math.max(0, Math.min(100, pt.y)) / 100) * 175 + 4"
              class="plot-dot-label"
            >
              {{ pt.name }}
            </text>
          </g>
        </svg>
      </div>
    </section>

    <!-- How to Sync -->
    <section class="mcit-section">
      <details class="mcit-card sync-details">
        <summary class="sync-summary">Maintainer Guide: Sync Results from MCITlib Validation Reports</summary>
        <p class="sync-copy">
          After exporting <code class="mcit-code-inline">report.json</code> or <code class="mcit-code-inline">report.csv</code> + <code class="mcit-code-inline">cells.csv</code> using <code class="mcit-code-inline">mcitlib.cli report</code> or <code class="mcit-code-inline">mcitlib.validation.summary</code>, update <code class="mcit-code-inline">docs/.vitepress/data/results.json</code> with:
        </p>
        <pre class="sync-pre"><code>python3 scripts/sync_results.py --report path/to/report.json --backbone llava
python3 scripts/sync_results.py --general path/to/general_scores.json --backbone llava
python3 scripts/sync_results.py --general-video path/to/general_video_scores.json --backbone videollava
npm run validate:results &amp;&amp; npm run docs:build</code></pre>
      </details>
    </section>
  </div>
</template>

<style scoped>
.lb-head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 1.25rem;
}

.lb-title {
  margin: 0.55rem 0 0;
  font-size: 2rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  color: var(--mcit-navy);
}

.lb-sub {
  margin: 0.55rem 0 0;
  font-size: 0.96rem;
  color: var(--mcit-text-muted);
  max-width: 700px;
  line-height: 1.58;
}

.lb-progress-card {
  min-width: 240px;
  background: var(--mcit-surface-alt);
  border: 1px solid var(--mcit-border);
  border-radius: 12px;
  padding: 0.95rem 1.15rem;
}

.lb-progress-num {
  font-size: 1.55rem;
  font-weight: 800;
  color: var(--vp-c-brand-1);
}

.lb-progress-label {
  font-size: 0.85rem;
  font-weight: 600;
  color: var(--vp-c-text-1);
}

.lb-progress-meta {
  margin-top: 0.25rem;
  font-size: 0.76rem;
  color: var(--mcit-text-muted);
}

.controls-card {
  margin-top: 1.65rem;
  background: var(--mcit-surface);
  border: 1px solid var(--mcit-border);
  border-radius: 12px;
  padding: 1rem 1.2rem;
  display: flex;
  flex-direction: column;
  gap: 0.85rem;
}

.control-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.7rem;
}

.control-row--wrap {
  justify-content: space-between;
}

.control-group {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.7rem;
}

.control-label {
  min-width: 82px;
  font-size: 0.8rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--mcit-text-muted);
}

.control-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
}

.seg-btn,
.chip-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.42rem 0.82rem;
  border-radius: 8px;
  border: 1px solid var(--mcit-border);
  background: var(--mcit-surface-alt);
  color: var(--vp-c-text-1);
  font-size: 0.84rem;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.14s ease;
}

.chip-btn {
  padding: 0.34rem 0.72rem;
  border-radius: 999px;
  font-size: 0.8rem;
}

.seg-tag {
  font-size: 0.72rem;
  padding: 0.08rem 0.38rem;
  border-radius: 4px;
  background: var(--mcit-surface);
  color: var(--mcit-text-muted);
}

.seg-btn.is-selected,
.chip-btn.is-selected {
  background: var(--vp-c-brand-3);
  border-color: var(--vp-c-brand-3);
  color: #ffffff;
}

.seg-btn.is-selected .seg-tag {
  background: rgba(255, 255, 255, 0.2);
  color: #ffffff;
}

.search-input {
  min-width: 230px;
  padding: 0.44rem 0.75rem;
  border-radius: 8px;
  border: 1px solid var(--mcit-border);
  background: var(--mcit-surface);
  color: var(--vp-c-text-1);
  font-size: 0.85rem;
}

.task-sequence-bar {
  padding-top: 0.65rem;
  border-top: 1px solid var(--mcit-border);
  font-size: 0.82rem;
  color: var(--mcit-text-muted);
}

.task-seq-items {
  margin-left: 0.35rem;
  font-family: var(--vp-font-family-mono);
  color: var(--vp-c-text-1);
}

.sortable {
  cursor: pointer;
  user-select: none;
}

.sortable:hover {
  color: var(--vp-c-brand-1);
}

.lb-table--dense th,
.lb-table--dense td {
  padding: 0.55rem 0.48rem;
  font-size: 0.8rem;
}

.method-cell {
  display: flex;
  flex-direction: column;
}

.method-cite {
  font-size: 0.76rem;
  color: var(--mcit-text-muted);
}

.cat-text {
  font-size: 0.81rem;
  color: var(--mcit-text-muted);
}

.cell-best {
  font-weight: 800;
  color: var(--vp-c-brand-1);
  text-decoration: underline;
  text-underline-offset: 3px;
}

.is-expanded td {
  background: var(--mcit-surface-alt);
}

.drawer-row td {
  padding: 0 !important;
  background: var(--mcit-surface-alt);
}

.drawer-panel {
  padding: 1rem 1.2rem 1.2rem;
}

.drawer-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
}

.drawer-meta {
  margin-left: 0.7rem;
  font-size: 0.8rem;
  color: var(--mcit-text-muted);
}

.drawer-actions {
  display: flex;
  gap: 0.5rem;
}

.repro-cmd-box {
  margin-top: 0.7rem;
  padding: 0.6rem 0.85rem;
  border-radius: 8px;
  background: #0f172a;
  color: #e2e8f0;
  font-size: 0.78rem;
  overflow-x: auto;
}

.matrix-wrap {
  margin-top: 0.9rem;
  overflow-x: auto;
}

.matrix-caption {
  font-size: 0.8rem;
  color: var(--mcit-text-muted);
  margin-bottom: 0.45rem;
}

.matrix-grid {
  border-collapse: collapse;
  font-size: 0.78rem;
  font-variant-numeric: tabular-nums;
  background: var(--mcit-surface);
  border: 1px solid var(--mcit-border);
}

.matrix-grid th,
.matrix-grid td {
  padding: 0.38rem 0.55rem;
  border: 1px solid var(--mcit-border);
  text-align: center;
  min-width: 68px;
}

.matrix-grid th {
  background: var(--mcit-surface-alt);
  font-weight: 700;
  text-align: left;
}

.matrix-upper {
  color: var(--mcit-text-muted);
  opacity: 0.45;
}

.card-h2 {
  margin: 0.4rem 0 0;
  font-size: 1.2rem;
  font-weight: 700;
}

.card-sub {
  margin: 0.3rem 0 0;
  font-size: 0.88rem;
  color: var(--mcit-text-muted);
}

.tradeoff-svg {
  width: 100%;
  height: auto;
  display: block;
}

.plot-bg {
  fill: var(--mcit-surface-alt);
  stroke: var(--mcit-border);
}

.plot-grid {
  stroke: var(--mcit-border);
  stroke-dasharray: 4 4;
}

.plot-axis {
  fill: var(--mcit-text-muted);
  font-size: 11.5px;
  font-weight: 600;
}

.plot-empty-title {
  fill: var(--vp-c-text-1);
  font-size: 14px;
  font-weight: 700;
}

.plot-empty-sub {
  fill: var(--mcit-text-muted);
  font-size: 11.5px;
}

.plot-dot {
  fill: var(--vp-c-brand-1);
  stroke: #ffffff;
  stroke-width: 1.5;
}

.plot-dot-label {
  fill: var(--vp-c-text-1);
  font-size: 10.5px;
  font-weight: 600;
}

.sync-summary {
  font-weight: 700;
  cursor: pointer;
  color: var(--vp-c-text-1);
}

.sync-copy {
  margin: 0.7rem 0;
  font-size: 0.88rem;
  color: var(--mcit-text-muted);
}

.sync-pre {
  margin: 0;
  padding: 0.8rem 0.95rem;
  border-radius: 8px;
  background: #0f172a;
  color: #e2e8f0;
  font-size: 0.8rem;
  overflow-x: auto;
}
</style>
