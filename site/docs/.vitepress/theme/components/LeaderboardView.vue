<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2025-2026 MCITlib authors -->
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

interface GeneralImageMetrics {
  pope: number | null
  mme: number | null
  mme_perception?: number | null
  mme_cognition?: number | null
  mmbench: number | null
  seed_bench: number | null
  avg: number | null
}

interface GeneralSourceEntry {
  status: StatusType
  metrics: GeneralImageMetrics
  provenance: Record<string, string | number | null> | null
}

interface GeneralEntry extends GeneralSourceEntry {
  by_source?: Record<string, GeneralSourceEntry>
}

interface GeneralBaselineEntry {
  label: string
  source_benchmark?: string
  metrics: GeneralImageMetrics
  provenance?: Record<string, string | number | null> | null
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
  provenance: Record<string, string | number | null> | null
}

type AnyEntry = McitEntry | GeneralEntry | GeneralVideoEntry

const GENERAL_SOURCES: { id: 'ucit' | 'mllm_dcl'; label: string; shortLabel: string; stage: string }[] = [
  { id: 'ucit', label: 'After UCIT (Task 6)', shortLabel: 'UCIT', stage: 'Task 6' },
  { id: 'mllm_dcl', label: 'After MLLM-DCL (Task 5)', shortLabel: 'MLLM-DCL', stage: 'Task 5' }
]

const CATEGORY_COLORS: Record<string, string> = {
  'Direct & Replay': '#0f766e',
  'Gradient & Subspace': '#2563eb',
  'MoE & Routing': '#9333ea',
  'Prompt / Comp. / Merge': '#d97706'
}

const selectedBackbone = ref<string>('llava')
const selectedBenchmark = ref<string>('ucit')
const selectedGeneralSource = ref<'ucit' | 'mllm_dcl'>('ucit')
const selectedCategory = ref<string>('All')
const searchQuery = ref<string>('')
const sortKey = ref<string>('mfn')
const sortDir = ref<'asc' | 'desc'>('desc')
const expandedMethod = ref<string | null>(null)
const copiedCmd = ref<string | null>(null)
const chartTab = ref<'plasticity' | 'retention'>('plasticity')
const tableView = ref<'summary' | 'matrices'>('summary')

const allEntries = results.entries as Record<string, Record<string, Record<string, AnyEntry>>>
const generalBaselines = (((results as unknown) as Record<string, unknown>).general_baselines ?? {}) as Record<
  string,
  Record<string, GeneralBaselineEntry>
>

function resolveGeneralEntry(entry: AnyEntry | undefined, sourceId: 'ucit' | 'mllm_dcl'): GeneralSourceEntry | undefined {
  if (!entry) return undefined
  const ge = entry as GeneralEntry
  if (ge.by_source && ge.by_source[sourceId]) {
    return ge.by_source[sourceId]
  }
  return ge
}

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

function generalSourceCompletedCount(backboneId: string, sourceId: 'ucit' | 'mllm_dcl'): number {
  const bucket = allEntries[backboneId]?.general ?? {}
  return Object.values(bucket).filter((entry) => resolveGeneralEntry(entry, sourceId)?.status === 'completed').length
}

function sliceCompletedCount(backboneId: string, benchmarkId: string): number {
  const bucket = allEntries[backboneId]?.[benchmarkId] ?? {}
  if (benchmarkId === 'general') {
    return GENERAL_SOURCES.reduce((acc, src) => acc + generalSourceCompletedCount(backboneId, src.id), 0)
  }
  return Object.values(bucket).filter((entry) => entry?.status === 'completed').length
}

function sliceTotalCount(benchmarkId: string): number {
  if (benchmarkId === 'general') {
    return catalog.methods.length * GENERAL_SOURCES.length
  }
  return catalog.methods.length
}

function backboneCompletedCount(backboneId: string): number {
  const bMap = allEntries[backboneId] ?? {}
  let count = 0
  for (const [benchId, benchBucket] of Object.entries(bMap)) {
    if (benchId === 'general') {
      count += GENERAL_SOURCES.reduce((acc, src) => acc + generalSourceCompletedCount(backboneId, src.id), 0)
    } else {
      count += Object.values(benchBucket).filter((entry) => entry?.status === 'completed').length
    }
  }
  return count
}

const globalProgress = computed(() => {
  let total = 0
  let completed = 0
  for (const [bId, bMap] of Object.entries(allEntries)) {
    for (const [benchId, benchBucket] of Object.entries(bMap)) {
      if (benchId === 'general') {
        total += Object.keys(benchBucket).length * GENERAL_SOURCES.length
        completed += GENERAL_SOURCES.reduce((acc, src) => acc + generalSourceCompletedCount(bId, src.id), 0)
      } else {
        for (const entry of Object.values(benchBucket)) {
          total += 1
          if (entry?.status === 'completed') completed += 1
        }
      }
    }
  }
  return { total, completed }
})

watch(selectedBackbone, () => {
  const allowed = activeBackboneObj.value.benchmarks
  if (!allowed.includes(selectedBenchmark.value)) {
    selectedBenchmark.value = allowed[0]
  }
  expandedMethod.value = null
})

watch(selectedBenchmark, (nextBench) => {
  if (nextBench === 'ucit' || nextBench === 'mllm_dcl') {
    selectedGeneralSource.value = nextBench
  }
  sortKey.value = isGeneral.value ? 'avg' : 'mfn'
  sortDir.value = 'desc'
  chartTab.value = isGeneral.value ? 'retention' : 'plasticity'
  if (isGeneral.value) {
    tableView.value = 'summary'
  }
  expandedMethod.value = null
})

watch(selectedGeneralSource, () => {
  expandedMethod.value = null
})

const rawEntries = computed<Record<string, AnyEntry>>(() => {
  const bucket = allEntries[selectedBackbone.value]?.[selectedBenchmark.value] ?? {}
  if (!isGeneralImage.value) return bucket
  const out: Record<string, AnyEntry> = {}
  for (const [mId, entry] of Object.entries(bucket)) {
    const resolved = resolveGeneralEntry(entry, selectedGeneralSource.value)
    if (resolved) out[mId] = resolved
  }
  return out
})

const activeGeneralSourceObj = computed(
  () => GENERAL_SOURCES.find((s) => s.id === selectedGeneralSource.value) ?? GENERAL_SOURCES[0]
)

const activeGeneralBaselines = computed(() => {
  if (!isGeneralImage.value) {
    return { zeroShot: null as GeneralBaselineEntry | null, joint: null as GeneralBaselineEntry | null }
  }
  const bbBase = generalBaselines[selectedBackbone.value] ?? {}
  return {
    zeroShot: bbBase.zero_shot ?? null,
    joint: bbBase[`${selectedGeneralSource.value}_joint`] ?? null
  }
})

const publishedCount = computed(() =>
  Object.values(rawEntries.value).filter((entry) => entry?.status === 'completed').length
)

const matricesPublishedCount = computed(() => {
  if (isGeneral.value) return 0
  return Object.values(rawEntries.value).filter((entry) => Boolean((entry as McitEntry | undefined)?.matrix)).length
})

const matrixRows = computed(() =>
  rows.value.filter(({ entry }) => Boolean((entry as McitEntry | undefined)?.matrix))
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

const activeMcitBenchmarkId = computed(() => {
  const isVideo = activeBackboneObj.value.modality === 'Video'
  if (isVideo) return 'cl_vista'
  if (isGeneralImage.value) return selectedGeneralSource.value
  return selectedBenchmark.value
})

const activeMcitBenchmarkName = computed(() => {
  return catalog.benchmarks.find((b) => b.id === activeMcitBenchmarkId.value)?.name ?? activeMcitBenchmarkId.value
})

interface RetentionPlotPoint {
  id: string
  name: string
  plotLabel: string
  category: string
  color: string
  mfn: number
  genAvg: number
  pope: number | null
  mme: number | null
  mmbench: number | null
  seed: number | null
  cx: number
  cy: number
  lx: number
  ly: number
  anchor: 'start' | 'end' | 'middle'
  isPareto: boolean
  needsLeader: boolean
}

const dualAxisPoints = computed(() => {
  const isVideo = activeBackboneObj.value.modality === 'Video'
  const genBench = isVideo ? 'general_video' : 'general'
  const mcitBench = activeMcitBenchmarkId.value
  const mcitBucket = allEntries[selectedBackbone.value]?.[mcitBench] ?? {}
  const genBucket = allEntries[selectedBackbone.value]?.[genBench] ?? {}
  const pts: {
    id: string
    name: string
    plotLabel: string
    category: string
    x: number
    y: number
    pope: number | null
    mme: number | null
    mmbench: number | null
    seed: number | null
  }[] = []
  for (const method of catalog.methods) {
    const mEntry = mcitBucket[method.id] as McitEntry | undefined
    const rawGen = genBucket[method.id]
    const gEntry = !isVideo && (mcitBench === 'ucit' || mcitBench === 'mllm_dcl')
      ? resolveGeneralEntry(rawGen, mcitBench)
      : (rawGen as (GeneralEntry | GeneralVideoEntry) | undefined)
    if (
      mEntry?.status === 'completed' &&
      gEntry?.status === 'completed' &&
      typeof mEntry.metrics?.mfn === 'number' &&
      typeof gEntry.metrics?.avg === 'number'
    ) {
      const gm = gEntry.metrics as GeneralImageMetrics
      pts.push({
        id: method.id,
        name: method.name,
        plotLabel: shortPlotLabel(method.name),
        category: method.category,
        x: mEntry.metrics.mfn,
        y: gEntry.metrics.avg,
        pope: typeof gm.pope === 'number' ? gm.pope : null,
        mme: typeof gm.mme === 'number' ? gm.mme : null,
        mmbench: typeof gm.mmbench === 'number' ? gm.mmbench : null,
        seed: typeof gm.seed_bench === 'number' ? gm.seed_bench : null
      })
    }
  }
  return pts
})

const retentionPlot = computed(() => {
  const raw = dualAxisPoints.value
  if (raw.length === 0) {
    return {
      points: [] as RetentionPlotPoint[],
      paretoPolyline: '',
      zeroShotAvg: null as number | null,
      zeroShotY: null as number | null,
      xTicks: [] as { val: number; pos: number }[],
      yTicks: [] as { val: number; pos: number }[]
    }
  }

  const isVideo = activeBackboneObj.value.modality === 'Video'
  const zsAvg = !isVideo ? (generalBaselines[selectedBackbone.value]?.zero_shot?.metrics?.avg ?? null) : null

  const minXRaw = Math.min(...raw.map((p) => p.x))
  const maxXRaw = Math.max(...raw.map((p) => p.x))
  const xSpanRaw = maxXRaw - minXRaw
  const xStep = xSpanRaw <= 22 ? 5 : 10
  const xMin = Math.max(0, Math.floor((minXRaw - 2.5) / xStep) * xStep)
  const xMax = Math.min(100, Math.ceil((maxXRaw + 2.5) / xStep) * xStep)
  const xSpan = Math.max(xStep * 2, xMax - xMin)

  const yVals = raw.map((p) => p.y).concat(typeof zsAvg === 'number' ? [zsAvg] : [])
  const minYRaw = Math.min(...yVals)
  const maxYRaw = Math.max(...yVals)
  const ySpanRaw = maxYRaw - minYRaw
  const yStep = ySpanRaw <= 15 ? 3 : ySpanRaw <= 28 ? 5 : 10
  const yMin = Math.max(0, Math.floor((minYRaw - 2.0) / yStep) * yStep)
  const yMax = Math.min(100, Math.ceil((maxYRaw + 2.0) / yStep) * yStep)
  const ySpan = Math.max(yStep * 2, yMax - yMin)

  const toX = (v: number) => PLOT_LEFT + ((v - xMin) / xSpan) * PLOT_W
  const toY = (v: number) => PLOT_BOTTOM - ((v - yMin) / ySpan) * PLOT_H

  // Pareto frontier maximizing both Continual MFN ↑ and General Norm. Avg ↑ (upper-right is better)
  const byXDesc = [...raw].sort((a, b) => b.x - a.x || b.y - a.y)
  const paretoIds = new Set<string>()
  const paretoItems: typeof raw = []
  let bestYSoFar = -Infinity
  for (const item of byXDesc) {
    if (item.y > bestYSoFar) {
      bestYSoFar = item.y
      paretoIds.add(item.id)
      paretoItems.push(item)
    }
  }
  paretoItems.sort((a, b) => a.x - b.x)
  const paretoPts = paretoItems.map((item) => ({ x: toX(item.x), y: toY(item.y) }))

  const coords = raw.map((item) => ({
    ...item,
    color: CATEGORY_COLORS[item.category] ?? '#2563eb',
    cx: toX(item.x),
    cy: toY(item.y),
    isPareto: paretoIds.has(item.id)
  }))

  interface Box { x1: number; y1: number; x2: number; y2: number }
  const placedBoxes: Box[] = []
  const overlapArea = (a: Box, b: Box): number => {
    const ox = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1))
    const oy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1))
    return ox * oy
  }

  const order = [...coords].sort((a, b) => Number(b.isPareto) - Number(a.isPareto) || b.cx - a.cx || a.cy - b.cy)
  const placedById = new Map<string, RetentionPlotPoint>()

  for (const item of order) {
    const textW = item.plotLabel.length * 6.0 + 4
    const textH = 12
    const candidates: { lx: number; ly: number; anchor: 'start' | 'end' | 'middle'; bias: number; leader: boolean }[] = [
      { lx: item.cx - 9, ly: item.cy + 3.5, anchor: 'end', bias: 0, leader: false },
      { lx: item.cx + 9, ly: item.cy + 3.5, anchor: 'start', bias: 1, leader: false },
      { lx: item.cx - 8, ly: item.cy - 9, anchor: 'end', bias: 3, leader: false },
      { lx: item.cx + 8, ly: item.cy - 9, anchor: 'start', bias: 4, leader: false },
      { lx: item.cx - 8, ly: item.cy + 15, anchor: 'end', bias: 5, leader: false },
      { lx: item.cx + 8, ly: item.cy + 15, anchor: 'start', bias: 6, leader: false },
      { lx: item.cx, ly: item.cy - 11, anchor: 'middle', bias: 7, leader: false },
      { lx: item.cx, ly: item.cy + 17, anchor: 'middle', bias: 8, leader: false },
      { lx: item.cx - 18, ly: item.cy - 16, anchor: 'end', bias: 16, leader: true },
      { lx: item.cx + 18, ly: item.cy - 16, anchor: 'start', bias: 17, leader: true },
      { lx: item.cx - 18, ly: item.cy + 22, anchor: 'end', bias: 18, leader: true },
      { lx: item.cx + 18, ly: item.cy + 22, anchor: 'start', bias: 19, leader: true },
      { lx: item.cx - 24, ly: item.cy + 30, anchor: 'end', bias: 22, leader: true },
      { lx: item.cx + 24, ly: item.cy + 30, anchor: 'start', bias: 23, leader: true }
    ]

    let bestCand = candidates[0]
    let bestBox: Box = { x1: 0, y1: 0, x2: 0, y2: 0 }
    let bestScore = Infinity

    for (const c of candidates) {
      const x1 = c.anchor === 'start' ? c.lx : c.anchor === 'end' ? c.lx - textW : c.lx - textW / 2
      const x2 = x1 + textW
      const y1 = c.ly - textH + 2
      const y2 = c.ly + 2
      const box: Box = { x1: x1 - 2, y1: y1 - 1.5, x2: x2 + 2, y2: y2 + 1.5 }

      let score = c.bias
      if (x1 < PLOT_LEFT + 4 || x2 > PLOT_RIGHT - 4 || y1 < PLOT_TOP + 3 || y2 > PLOT_BOTTOM - 3) {
        score += 50000
      }
      for (const other of coords) {
        const r = other.isPareto ? 9 : 7.5
        const dotBox: Box = { x1: other.cx - r, y1: other.cy - r, x2: other.cx + r, y2: other.cy + r }
        const ov = overlapArea(box, dotBox)
        if (ov > 0) score += 2000 + ov * 40
      }
      for (const prev of placedBoxes) {
        const ov = overlapArea(box, prev)
        if (ov > 0) score += 1500 + ov * 25
      }
      if (score < bestScore) {
        bestScore = score
        bestCand = c
        bestBox = box
      }
    }

    placedBoxes.push(bestBox)
    placedById.set(item.id, {
      id: item.id,
      name: item.name,
      plotLabel: item.plotLabel,
      category: item.category,
      color: item.color,
      mfn: item.x,
      genAvg: item.y,
      pope: item.pope,
      mme: item.mme,
      mmbench: item.mmbench,
      seed: item.seed,
      cx: item.cx,
      cy: item.cy,
      lx: bestCand.lx,
      ly: bestCand.ly,
      anchor: bestCand.anchor,
      isPareto: item.isPareto,
      needsLeader: bestCand.leader
    })
  }

  const pts = coords.map((item) => placedById.get(item.id)!)
  const xTicks: { val: number; pos: number }[] = []
  for (let v = xMin; v <= xMax; v += xStep) {
    xTicks.push({ val: v, pos: toX(v) })
  }
  const yTicks: { val: number; pos: number }[] = []
  for (let v = yMin; v <= yMax; v += yStep) {
    yTicks.push({ val: v, pos: toY(v) })
  }

  return {
    points: pts,
    paretoPolyline: paretoPts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' '),
    zeroShotAvg: zsAvg,
    zeroShotY: typeof zsAvg === 'number' && zsAvg >= yMin && zsAvg <= yMax ? toY(zsAvg) : null,
    xTicks,
    yTicks
  }
})

interface TradeoffPlotPoint {
  id: string
  name: string
  plotLabel: string
  category: string
  color: string
  bwt: number
  mft: number
  mfn: number
  maa: number | null
  cx: number
  cy: number
  lx: number
  ly: number
  anchor: 'start' | 'end' | 'middle'
  isPareto: boolean
  needsLeader: boolean
}

const PLOT_LEFT = 72
const PLOT_RIGHT = 728
const PLOT_TOP = 24
const PLOT_BOTTOM = 228
const PLOT_W = PLOT_RIGHT - PLOT_LEFT
const PLOT_H = PLOT_BOTTOM - PLOT_TOP

function shortPlotLabel(name: string): string {
  if (name === 'Experience Replay') return 'Replay'
  return name
}

const plasticityPlot = computed(() => {
  const bucket = allEntries[selectedBackbone.value]?.[activeMcitBenchmarkId.value] ?? {}
  const raw: { id: string; name: string; plotLabel: string; category: string; bwt: number; mft: number; mfn: number; maa: number | null }[] = []
  for (const method of catalog.methods) {
    const entry = bucket[method.id] as McitEntry | undefined
    if (
      entry?.status === 'completed' &&
      typeof entry.metrics?.mft === 'number' &&
      typeof entry.metrics?.bwt === 'number' &&
      typeof entry.metrics?.mfn === 'number'
    ) {
      raw.push({
        id: method.id,
        name: method.name,
        plotLabel: shortPlotLabel(method.name),
        category: method.category,
        bwt: entry.metrics.bwt,
        mft: entry.metrics.mft,
        mfn: entry.metrics.mfn,
        maa: entry.metrics.maa
      })
    }
  }

  if (raw.length === 0) {
    return {
      points: [] as TradeoffPlotPoint[],
      paretoPolyline: '',
      zeroBwtX: null as number | null,
      xTicks: [] as { val: number; pos: number }[],
      yTicks: [] as { val: number; pos: number }[]
    }
  }

  const minBwtRaw = Math.min(...raw.map((p) => p.bwt))
  const maxBwtRaw = Math.max(...raw.map((p) => p.bwt))
  const xStep = 5
  const xMin = Math.floor((minBwtRaw - 1.8) / xStep) * xStep
  const xMax = Math.max(2, Math.ceil(maxBwtRaw + 1.8))

  const minMftRaw = Math.min(...raw.map((p) => p.mft))
  const maxMftRaw = Math.max(...raw.map((p) => p.mft))
  const rawSpan = maxMftRaw - minMftRaw
  const yStep = rawSpan <= 22 ? 5 : 10
  const yMin = Math.max(0, Math.floor((minMftRaw - 3) / yStep) * yStep)
  const yMax = Math.min(100, Math.ceil((maxMftRaw + 3) / yStep) * yStep)
  const ySpan = Math.max(yStep * 2, yMax - yMin)

  const toX = (v: number) => PLOT_LEFT + ((v - xMin) / (xMax - xMin)) * PLOT_W
  const toY = (v: number) => PLOT_BOTTOM - ((v - yMin) / ySpan) * PLOT_H

  // Pareto frontier maximizing both Stability (BWT ↑) and Plasticity (MFT ↑): upper-right is better
  const byBwtDesc = [...raw].sort((a, b) => b.bwt - a.bwt || b.mft - a.mft)
  const paretoIds = new Set<string>()
  const paretoItems: typeof raw = []
  let bestMftSoFar = -Infinity
  for (const item of byBwtDesc) {
    if (item.mft > bestMftSoFar) {
      bestMftSoFar = item.mft
      paretoIds.add(item.id)
      paretoItems.push(item)
    }
  }
  paretoItems.sort((a, b) => a.bwt - b.bwt)
  const paretoPts = paretoItems.map((item) => ({ x: toX(item.bwt), y: toY(item.mft) }))

  const coords = raw.map((item) => ({
    ...item,
    color: CATEGORY_COLORS[item.category] ?? '#2563eb',
    cx: toX(item.bwt),
    cy: toY(item.mft),
    isPareto: paretoIds.has(item.id)
  }))

  // Greedy 2D collision-aware label placement
  interface Box { x1: number; y1: number; x2: number; y2: number }
  const placedBoxes: Box[] = []
  const overlapArea = (a: Box, b: Box): number => {
    const ox = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1))
    const oy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1))
    return ox * oy
  }

  const order = [...coords].sort((a, b) => Number(b.isPareto) - Number(a.isPareto) || b.cx - a.cx || a.cy - b.cy)
  const placedById = new Map<string, TradeoffPlotPoint>()

  for (const item of order) {
    const textW = item.plotLabel.length * 6.0 + 4
    const textH = 12
    const candidates: { lx: number; ly: number; anchor: 'start' | 'end' | 'middle'; bias: number; leader: boolean }[] = [
      { lx: item.cx - 9, ly: item.cy + 3.5, anchor: 'end', bias: 0, leader: false },
      { lx: item.cx + 9, ly: item.cy + 3.5, anchor: 'start', bias: 1, leader: false },
      { lx: item.cx - 8, ly: item.cy - 9, anchor: 'end', bias: 3, leader: false },
      { lx: item.cx + 8, ly: item.cy - 9, anchor: 'start', bias: 4, leader: false },
      { lx: item.cx - 8, ly: item.cy + 15, anchor: 'end', bias: 5, leader: false },
      { lx: item.cx + 8, ly: item.cy + 15, anchor: 'start', bias: 6, leader: false },
      { lx: item.cx, ly: item.cy - 11, anchor: 'middle', bias: 7, leader: false },
      { lx: item.cx, ly: item.cy + 17, anchor: 'middle', bias: 8, leader: false },
      { lx: item.cx - 18, ly: item.cy - 16, anchor: 'end', bias: 16, leader: true },
      { lx: item.cx + 18, ly: item.cy - 16, anchor: 'start', bias: 17, leader: true },
      { lx: item.cx - 18, ly: item.cy + 22, anchor: 'end', bias: 18, leader: true },
      { lx: item.cx + 18, ly: item.cy + 22, anchor: 'start', bias: 19, leader: true },
      { lx: item.cx - 24, ly: item.cy + 30, anchor: 'end', bias: 22, leader: true },
      { lx: item.cx + 24, ly: item.cy + 30, anchor: 'start', bias: 23, leader: true }
    ]

    let bestCand = candidates[0]
    let bestBox: Box = { x1: 0, y1: 0, x2: 0, y2: 0 }
    let bestScore = Infinity

    for (const c of candidates) {
      const x1 = c.anchor === 'start' ? c.lx : c.anchor === 'end' ? c.lx - textW : c.lx - textW / 2
      const x2 = x1 + textW
      const y1 = c.ly - textH + 2
      const y2 = c.ly + 2
      const box: Box = { x1: x1 - 2, y1: y1 - 1.5, x2: x2 + 2, y2: y2 + 1.5 }

      let score = c.bias
      if (x1 < PLOT_LEFT + 4 || x2 > PLOT_RIGHT - 4 || y1 < PLOT_TOP + 3 || y2 > PLOT_BOTTOM - 3) {
        score += 50000
      }
      for (const other of coords) {
        const r = other.isPareto ? 9 : 7.5
        const dotBox: Box = { x1: other.cx - r, y1: other.cy - r, x2: other.cx + r, y2: other.cy + r }
        const ov = overlapArea(box, dotBox)
        if (ov > 0) score += 2000 + ov * 40
      }
      for (const prev of placedBoxes) {
        const ov = overlapArea(box, prev)
        if (ov > 0) score += 1500 + ov * 25
      }
      if (score < bestScore) {
        bestScore = score
        bestCand = c
        bestBox = box
      }
    }

    placedBoxes.push(bestBox)
    placedById.set(item.id, {
      ...item,
      lx: bestCand.lx,
      ly: bestCand.ly,
      anchor: bestCand.anchor,
      needsLeader: bestCand.leader
    })
  }

  const pts = coords.map((item) => placedById.get(item.id)!)

  const xTicks: { val: number; pos: number }[] = []
  for (let v = xMin; v <= 0; v += xStep) {
    xTicks.push({ val: v, pos: toX(v) })
  }

  const yTicks: { val: number; pos: number }[] = []
  for (let v = yMin; v <= yMax; v += yStep) {
    yTicks.push({ val: v, pos: toY(v) })
  }

  return {
    points: pts,
    paretoPolyline: paretoPts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' '),
    zeroBwtX: xMin <= 0 && xMax >= 0 ? toX(0) : null,
    xTicks,
    yTicks
  }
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

function formatDelta(val: number | null | undefined, base: number | null | undefined, digits = 2): string {
  if (typeof val !== 'number' || typeof base !== 'number') return ''
  const diff = val - base
  return `${diff >= 0 ? '+' : ''}${diff.toFixed(digits)}`
}

function deltaClass(val: number | null | undefined, base: number | null | undefined, scale = 1): string {
  if (typeof val !== 'number' || typeof base !== 'number') return ''
  const diff = (val - base) / scale
  if (diff >= -0.5) return 'delta-pos'
  if (diff >= -3.0) return 'delta-mid'
  return 'delta-neg'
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

function detailButtonLabel(methodId: string, entry: AnyEntry | undefined): string {
  if (expandedMethod.value === methodId) return 'Hide'
  if (isGeneralImage.value) return 'Details'
  if (isGeneral.value) return 'CLI'
  return (entry as McitEntry | undefined)?.matrix ? 'Matrix' : 'Details'
}

function reproCommand(methodId: string): string {
  const b = selectedBackbone.value
  const bm = selectedBenchmark.value
  if (bm === 'general') {
    return `mcitlib eval --backbone ${b} --method ${methodId} --benchmark general --source-benchmark ${selectedGeneralSource.value} --paths configs/paths.yaml --gpus 0,1`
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
          Compare all <strong>17 continual learning methods</strong> across 4 MLLM backbones, 4 continual learning benchmarks, and 2 general evaluation suites (image &amp; video). Click column headers to sort or expand any row to inspect CLI commands and per-task accuracy matrices.
        </p>
      </div>
      <div class="lb-progress-card">
        <div class="lb-progress-num">{{ publishedCount }} / {{ catalog.methods.length }}</div>
        <div class="lb-progress-label">Methods published in active slice</div>
        <div class="lb-progress-meta">
          {{ globalProgress.completed }} / {{ globalProgress.total }} runs published overall
        </div>
        <div class="lb-progress-meta">
          {{ results.updated_at ? `Snapshot: ${results.updated_at}` : 'Schema v1.0 · Synced from report.json' }}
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
            <span v-if="backboneCompletedCount(bb.id) > 0" class="seg-tag seg-tag--live">
              {{ backboneCompletedCount(bb.id) }} live
            </span>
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
            <span
              v-if="sliceCompletedCount(selectedBackbone, bm.id) > 0"
              class="seg-tag seg-tag--live"
            >
              {{ sliceCompletedCount(selectedBackbone, bm.id) }}/{{ sliceTotalCount(bm.id) }}
            </span>
          </button>
        </div>
      </div>

      <div v-if="isGeneralImage" class="control-row">
        <span class="control-label">Checkpoint</span>
        <div class="control-pills">
          <button
            v-for="src in GENERAL_SOURCES"
            :key="src.id"
            type="button"
            class="seg-btn"
            :class="{ 'is-selected': selectedGeneralSource === src.id }"
            @click="selectedGeneralSource = src.id"
          >
            <span>{{ src.label }}</span>
            <span
              v-if="generalSourceCompletedCount(selectedBackbone, src.id) > 0"
              class="seg-tag seg-tag--live"
            >
              {{ generalSourceCompletedCount(selectedBackbone, src.id) }}/{{ catalog.methods.length }}
            </span>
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

    <!-- Unified Experimental Protocol Banner -->
    <section class="protocol-section">
      <details class="protocol-card">
        <summary class="protocol-summary">
          <div class="protocol-summary-main">
            <span class="mcit-pill mcit-pill--amber">Unified Protocol</span>
            <span class="protocol-headline">
              All 17 methods are benchmarked under a <strong>standardized shared protocol</strong> (not individually hyperparameter-tuned per method) to ensure fair out-of-the-box comparability.
            </span>
          </div>
          <span class="protocol-toggle-hint">View full protocol &amp; hyperparameters ▾</span>
        </summary>

        <div class="protocol-body">
          <p class="protocol-disclaimer">
            <strong>Fairness Note:</strong> Results below reflect unified MCITlib v4.0.0 defaults rather than per-method hyperparameter sweeps. Individual algorithms may achieve stronger scores with dedicated per-method tuning. Inspect the exact expanded CLI flags for any method and task via <code class="mcit-code-inline">mcitlib config expand --method &lt;id&gt; --benchmark &lt;bench&gt; --task 1</code>.
          </p>

          <div class="protocol-grid">
            <div class="protocol-item">
              <div class="protocol-item-title">Shared Optimization (Image Tracks)</div>
              <ul>
                <li>Effective global batch size: <strong>64</strong> (invariant across <code class="mcit-code-inline">--gpus</code> counts via automatic microbatch / grad-accum scaling)</li>
                <li>Learning rate: <strong>2e-4</strong> (<code class="mcit-code-inline">mm_projector_lr = 2e-5</code>), <strong>cosine</strong> schedule, warmup <strong>0.03</strong> (<strong>0.05</strong> for Octopus), weight decay <strong>0.0</strong></li>
                <li>Precision &amp; context: <strong>bf16</strong> + TF32, <code class="mcit-code-inline">model_max_length = 2048</code> (<strong>4096</strong> for Octopus), <code class="mcit-code-inline">image_aspect_ratio = pad</code></li>
                <li>DeepSpeed <strong>ZeRO-2</strong> (ZeRO-3 offload for ModalPrompt)</li>
              </ul>
            </div>

            <div class="protocol-item">
              <div class="protocol-item-title">Unified Task Schedules</div>
              <ul>
                <li><strong>UCIT (6 tasks):</strong> <strong>1 epoch</strong> per task across all 6 tasks</li>
                <li><strong>MLLM-DCL (5 tasks):</strong> <strong>1 / 3 / 1 / 2 / 1</strong> epochs (<code class="mcit-code-inline">RS / Med / AD / Sci / Fin</code>; <strong>1</strong> epoch/task for ModalPrompt)</li>
                <li><strong>MLLM-ACL (4 tasks):</strong> <strong>3 / 1 / 1 / 3</strong> epochs (<code class="mcit-code-inline">OCR / Math / VP / APP</code>; <strong>3 / 1 / 1 / 1</strong> for ModalPrompt)</li>
                <li><strong>MR-LoRA router stage:</strong> 30 epochs on top of trained domain experts</li>
              </ul>
            </div>

            <div class="protocol-item">
              <div class="protocol-item-title">Adapter &amp; Prompt Defaults</div>
              <ul>
                <li><strong>Standard LoRA / subspace:</strong> rank <strong>r = 32</strong> (typically <code class="mcit-code-inline">alpha = 64</code>; KeepLoRA uses <code class="mcit-code-inline">alpha = 8</code> on UCIT, <code class="mcit-code-inline">64</code> on DCL/ACL; PCLR compresses to <code class="mcit-code-inline">r = 16/32</code>)</li>
                <li><strong>MoE &amp; orthogonal families:</strong> MoE methods split total rank across experts (<code class="mcit-code-inline">r = 32–36</code>); O-LoRA, HiDe, and DISCO use cumulative capacity (<code class="mcit-code-inline">r = 128/160/192</code>)</li>
                <li><strong>ModalPrompt:</strong> dual-modality prompts with <code class="mcit-code-inline">prefix_len = 10</code></li>
              </ul>
            </div>

            <div class="protocol-item">
              <div class="protocol-item-title">Deterministic Evaluation &amp; Caveats</div>
              <ul>
                <li>Greedy decoding (<code class="mcit-code-inline">temperature = 0</code>, <code class="mcit-code-inline">num_beams = 1</code>, <code class="mcit-code-inline">max_new_tokens = 128</code> on UCIT &amp; MLLM-DCL) with padded image aspect ratio on both LLaVA-1.5-7B and InternVL-Chat-7B</li>
                <li><code class="mcit-code-inline">--validation-fixes</code> enabled by default (<a :href="withBase('/guide/configuration.html')">Configuration Guide</a>)</li>
                <li><strong>MR-LoRA*</strong> uses retrospective routing over the full expert pool; <strong>SMoLoRA</strong> retains upstream hard Top-1 routing</li>
                <li>Hardware / GPU-hour efficiency metrics are intentionally omitted here until strictly GPU-count- and checkpointing-aligned runs are collected</li>
              </ul>
            </div>
          </div>
        </div>
      </details>
    </section>

    <!-- Table / All Matrices -->
    <section class="mcit-section">
      <div v-if="!isGeneral && matricesPublishedCount > 0" class="view-toolbar">
        <div class="control-pills">
          <button
            type="button"
            class="seg-btn"
            :class="{ 'is-selected': tableView === 'summary' }"
            @click="tableView = 'summary'"
          >
            <span>Summary Table</span>
          </button>
          <button
            type="button"
            class="seg-btn"
            :class="{ 'is-selected': tableView === 'matrices' }"
            @click="tableView = 'matrices'"
          >
            <span>All Matrices</span>
            <span class="seg-tag seg-tag--live">{{ matricesPublishedCount }}/{{ catalog.methods.length }}</span>
          </button>
        </div>

        <div v-if="tableView === 'matrices'" class="view-toolbar-sort">
          <span class="control-label">Sort cards by</span>
          <div class="control-pills">
            <button
              v-for="k in (['mfn', 'maa', 'mft', 'bwt'] as const)"
              :key="k"
              type="button"
              class="chip-btn"
              :class="{ 'is-selected': sortKey === k }"
              @click="toggleSort(k)"
            >
              {{ k.toUpperCase() }} {{ sortKey === k ? (sortDir === 'desc' ? '▼' : '▲') : '' }}
            </button>
          </div>
        </div>
      </div>

      <div v-if="tableView === 'summary' || isGeneral" class="mcit-table-wrap">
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
                <th class="mcit-num sortable" @click="toggleSort('pope')">
                  POPE ↑ <span v-if="sortKey === 'pope'">{{ sortDir === 'desc' ? '▼' : '▲' }}</span>
                </th>
                <th class="mcit-num sortable" @click="toggleSort('mme')">
                  MME ↑ <span v-if="sortKey === 'mme'">{{ sortDir === 'desc' ? '▼' : '▲' }}</span>
                </th>
                <th class="mcit-num sortable" @click="toggleSort('mmbench')">
                  MMBench ↑ <span v-if="sortKey === 'mmbench'">{{ sortDir === 'desc' ? '▼' : '▲' }}</span>
                </th>
                <th class="mcit-num sortable" @click="toggleSort('seed_bench')">
                  SEED ↑ <span v-if="sortKey === 'seed_bench'">{{ sortDir === 'desc' ? '▼' : '▲' }}</span>
                </th>
                <th class="mcit-num sortable" @click="toggleSort('avg')">
                  Norm. Avg ↑ <span v-if="sortKey === 'avg'">{{ sortDir === 'desc' ? '▼' : '▲' }}</span>
                </th>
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
            <template v-if="isGeneralImage && (activeGeneralBaselines.zeroShot || activeGeneralBaselines.joint)">
              <tr v-if="activeGeneralBaselines.zeroShot" class="ref-row">
                <td>
                  <div class="method-cell">
                    <strong>Zero-Shot (Pretrained Base)</strong>
                    <span class="method-cite">{{ activeBackboneObj.name }} before continual tuning</span>
                  </div>
                </td>
                <td><code class="mcit-code-inline">zero_shot</code></td>
                <td><span class="cat-text">Reference Baseline</span></td>
                <td><code class="mcit-code-inline">base</code></td>
                <td class="mcit-num">{{ formatMetric(activeGeneralBaselines.zeroShot.metrics.pope) }}</td>
                <td class="mcit-num">{{ formatMetric(activeGeneralBaselines.zeroShot.metrics.mme) }}</td>
                <td class="mcit-num">{{ formatMetric(activeGeneralBaselines.zeroShot.metrics.mmbench) }}</td>
                <td class="mcit-num">{{ formatMetric(activeGeneralBaselines.zeroShot.metrics.seed_bench) }}</td>
                <td class="mcit-num"><strong>{{ formatMetric(activeGeneralBaselines.zeroShot.metrics.avg) }}</strong></td>
                <td><span class="mcit-pill mcit-pill--blue">Base</span></td>
                <td><span class="ref-dash">—</span></td>
              </tr>
              <tr v-if="activeGeneralBaselines.joint" class="ref-row ref-row--sep">
                <td>
                  <div class="method-cell">
                    <strong>Joint Training ({{ activeGeneralSourceObj.shortLabel }})</strong>
                    <span class="method-cite">Multi-task oracle upper bound</span>
                  </div>
                </td>
                <td><code class="mcit-code-inline">joint</code></td>
                <td><span class="cat-text">Reference Baseline</span></td>
                <td><code class="mcit-code-inline">llava</code></td>
                <td class="mcit-num">{{ formatMetric(activeGeneralBaselines.joint.metrics.pope) }}</td>
                <td class="mcit-num">{{ formatMetric(activeGeneralBaselines.joint.metrics.mme) }}</td>
                <td class="mcit-num">{{ formatMetric(activeGeneralBaselines.joint.metrics.mmbench) }}</td>
                <td class="mcit-num">{{ formatMetric(activeGeneralBaselines.joint.metrics.seed_bench) }}</td>
                <td class="mcit-num">
                  <strong>{{ formatMetric(activeGeneralBaselines.joint.metrics.avg) }}</strong>
                  <span
                    v-if="activeGeneralBaselines.zeroShot"
                    class="delta-chip"
                    :class="deltaClass(activeGeneralBaselines.joint.metrics.avg, activeGeneralBaselines.zeroShot.metrics.avg)"
                  >
                    {{ formatDelta(activeGeneralBaselines.joint.metrics.avg, activeGeneralBaselines.zeroShot.metrics.avg, 1) }}
                  </span>
                </td>
                <td><span class="mcit-pill mcit-pill--amber">Upper</span></td>
                <td><span class="ref-dash">—</span></td>
              </tr>
            </template>

            <template v-for="{ method, entry } in rows" :key="method.id">
              <tr :class="{ 'is-expanded': expandedMethod === method.id }">
                <td>
                  <div class="method-cell">
                    <strong>
                      {{ method.name }}<sup v-if="entry?.provenance?.note" class="method-star" :title="entry.provenance.note">*</sup>
                    </strong>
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
                    <span>{{ formatMetric((entry as GeneralEntry)?.metrics?.avg) }}</span>
                    <span
                      v-if="activeGeneralBaselines.zeroShot && typeof (entry as GeneralEntry)?.metrics?.avg === 'number'"
                      class="delta-chip"
                      :class="deltaClass((entry as GeneralEntry)?.metrics?.avg, activeGeneralBaselines.zeroShot.metrics.avg)"
                      :title="`Delta vs Zero-Shot Base (${formatMetric(activeGeneralBaselines.zeroShot.metrics.avg)})`"
                    >
                      {{ formatDelta((entry as GeneralEntry)?.metrics?.avg, activeGeneralBaselines.zeroShot.metrics.avg, 1) }}
                    </span>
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
                    {{ detailButtonLabel(method.id, entry) }}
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

                    <div v-if="entry?.provenance?.note" class="drawer-note">
                      <strong>Protocol note:</strong> {{ entry.provenance.note }}
                    </div>

                    <div class="repro-cmd-box">
                      <code>{{ reproCommand(method.id) }}</code>
                    </div>

                    <div v-if="isGeneralImage && (entry as GeneralEntry)?.metrics?.avg != null" class="gen-breakdown-grid">
                      <div class="gen-breakdown-card">
                        <div class="gen-breakdown-label">POPE (Macro F1 %)</div>
                        <div class="gen-breakdown-val">
                          {{ formatMetric((entry as GeneralEntry).metrics.pope) }}
                          <span
                            v-if="activeGeneralBaselines.zeroShot"
                            class="delta-chip"
                            :class="deltaClass((entry as GeneralEntry).metrics.pope, activeGeneralBaselines.zeroShot.metrics.pope)"
                          >
                            {{ formatDelta((entry as GeneralEntry).metrics.pope, activeGeneralBaselines.zeroShot.metrics.pope) }} vs ZS
                          </span>
                        </div>
                      </div>
                      <div class="gen-breakdown-card">
                        <div class="gen-breakdown-label">MME Total (Perception + Cognition)</div>
                        <div class="gen-breakdown-val">
                          {{ formatMetric((entry as GeneralEntry).metrics.mme) }}
                          <span
                            v-if="activeGeneralBaselines.zeroShot"
                            class="delta-chip"
                            :class="deltaClass((entry as GeneralEntry).metrics.mme, activeGeneralBaselines.zeroShot.metrics.mme, 28)"
                          >
                            {{ formatDelta((entry as GeneralEntry).metrics.mme, activeGeneralBaselines.zeroShot.metrics.mme, 1) }} vs ZS
                          </span>
                        </div>
                        <div class="gen-breakdown-sub">
                          P: {{ formatMetric((entry as GeneralEntry).metrics.mme_perception) }} / 2000 |
                          C: {{ formatMetric((entry as GeneralEntry).metrics.mme_cognition) }} / 800 |
                          Norm: {{ typeof (entry as GeneralEntry).metrics.mme === 'number' ? (((entry as GeneralEntry).metrics.mme as number) / 28).toFixed(2) : '—' }}%
                        </div>
                      </div>
                      <div class="gen-breakdown-card">
                        <div class="gen-breakdown-label">MMBench (Offline %)</div>
                        <div class="gen-breakdown-val">
                          {{ formatMetric((entry as GeneralEntry).metrics.mmbench) }}
                          <span
                            v-if="activeGeneralBaselines.zeroShot"
                            class="delta-chip"
                            :class="deltaClass((entry as GeneralEntry).metrics.mmbench, activeGeneralBaselines.zeroShot.metrics.mmbench)"
                          >
                            {{ formatDelta((entry as GeneralEntry).metrics.mmbench, activeGeneralBaselines.zeroShot.metrics.mmbench) }} vs ZS
                          </span>
                        </div>
                      </div>
                      <div class="gen-breakdown-card">
                        <div class="gen-breakdown-label">SEED-Bench (Image %)</div>
                        <div class="gen-breakdown-val">
                          {{ formatMetric((entry as GeneralEntry).metrics.seed_bench) }}
                          <span
                            v-if="activeGeneralBaselines.zeroShot"
                            class="delta-chip"
                            :class="deltaClass((entry as GeneralEntry).metrics.seed_bench, activeGeneralBaselines.zeroShot.metrics.seed_bench)"
                          >
                            {{ formatDelta((entry as GeneralEntry).metrics.seed_bench, activeGeneralBaselines.zeroShot.metrics.seed_bench) }} vs ZS
                          </span>
                        </div>
                      </div>
                    </div>

                    <div v-if="!isGeneral" class="matrix-wrap">
                      <template v-if="(entry as McitEntry)?.matrix">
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
                                :class="{ 'matrix-upper': cIdx > rIdx, 'matrix-diag': cIdx === rIdx }"
                                :style="cIdx <= rIdx ? cellBgStyle((entry as McitEntry)?.matrix?.[rIdx]?.[cIdx]) : {}"
                              >
                                <template v-if="cIdx > rIdx">-</template>
                                <template v-else-if="typeof (entry as McitEntry)?.matrix?.[rIdx]?.[cIdx] === 'number'">
                                  {{ ((entry as McitEntry).matrix![rIdx][cIdx] as number).toFixed(2) }}
                                </template>
                                <template v-else>—</template>
                              </td>
                            </tr>
                          </tbody>
                        </table>
                      </template>
                      <div v-else class="matrix-pending-note">
                        Per-task {{ activeBenchmarkObj.tasks.length }} × {{ activeBenchmarkObj.tasks.length }} lower-triangular accuracy matrix will populate here once <code class="mcit-code-inline">cells.csv</code> is synced via <code class="mcit-code-inline">sync_results.py</code>.
                      </div>
                    </div>
                  </div>
                </td>
              </tr>
            </template>
          </tbody>
        </table>
      </div>

      <div v-else class="matrix-gallery">
        <div
          v-for="({ method, entry }, idx) in matrixRows"
          :key="method.id"
          class="matrix-card"
        >
          <div class="matrix-card-head">
            <div class="matrix-card-title">
              <span class="matrix-rank">#{{ idx + 1 }}</span>
              <strong>
                {{ method.name }}<sup v-if="entry?.provenance?.note" class="method-star" :title="entry.provenance.note">*</sup>
              </strong>
              <code class="mcit-code-inline">{{ method.id }}</code>
              <span class="cat-text">{{ method.category }}</span>
            </div>
            <div class="matrix-card-metrics">
              <span class="matrix-metric-chip" :class="{ 'cell-best': isBest('mft', (entry as McitEntry)?.metrics?.mft) }">
                MFT {{ formatMetric((entry as McitEntry)?.metrics?.mft) }}
              </span>
              <span class="matrix-metric-chip" :class="{ 'cell-best': isBest('mfn', (entry as McitEntry)?.metrics?.mfn) }">
                MFN {{ formatMetric((entry as McitEntry)?.metrics?.mfn) }}
              </span>
              <span class="matrix-metric-chip" :class="{ 'cell-best': isBest('maa', (entry as McitEntry)?.metrics?.maa) }">
                MAA {{ formatMetric((entry as McitEntry)?.metrics?.maa) }}
              </span>
              <span class="matrix-metric-chip" :class="{ 'cell-best': isBest('bwt', (entry as McitEntry)?.metrics?.bwt) }">
                BWT {{ formatMetric((entry as McitEntry)?.metrics?.bwt) }}
              </span>
            </div>
          </div>

          <div class="matrix-card-body">
            <table class="matrix-grid matrix-grid--compact">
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
                    :class="{ 'matrix-upper': cIdx > rIdx, 'matrix-diag': cIdx === rIdx }"
                    :style="cIdx <= rIdx ? cellBgStyle((entry as McitEntry)?.matrix?.[rIdx]?.[cIdx]) : {}"
                  >
                    <template v-if="cIdx > rIdx">-</template>
                    <template v-else-if="typeof (entry as McitEntry)?.matrix?.[rIdx]?.[cIdx] === 'number'">
                      {{ ((entry as McitEntry).matrix![rIdx][cIdx] as number).toFixed(2) }}
                    </template>
                    <template v-else>—</template>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <p v-if="!isGeneral && publishedCount > 0" class="table-footnote">
        <strong>Notes:</strong> Column-best accuracy metrics (MFT, MFN, MAA, BWT) are highlighted in bold blue.
        <template v-if="selectedBenchmark === 'ucit' || selectedBenchmark === 'mllm_dcl'">
          <strong>* MR-LoRA</strong> uses <em>retrospective routing</em> over the full expert pool on {{ activeBenchmarkObj.name }} (<a :href="withBase('/guide/configuration.html#mr-lora-routed-image-evaluation')">protocol details</a>).
        </template>
      </p>
      <p v-else-if="isGeneralImage && publishedCount > 0" class="table-footnote">
        <strong>Notes:</strong> Evaluated on the final checkpoint of each method ({{ activeGeneralSourceObj.label }}) with greedy decoding.
        <strong>Norm. Avg (%)</strong> = (POPE + MME / 28 + MMBench + SEED-Bench) / 4, normalizing MME total (Perception [0–2000] + Cognition [0–800], max 2800) onto the [0, 100] scale so all four suites carry equal weight. Inline badges show Δ vs. Zero-Shot Base. Bold blue marks the column-best continual learning method (excluding Zero-Shot / Joint reference rows).
      </p>
    </section>

    <!-- Interactive Trade-off Chart -->
    <section class="mcit-section">
      <div class="mcit-card">
        <div class="chart-head">
          <div>
            <span class="mcit-pill mcit-pill--green">
              {{ chartTab === 'plasticity' ? 'Stability–Plasticity Frontier' : 'Dual-Axis Retention Trade-off' }}
            </span>
            <h2 class="card-h2">
              <template v-if="chartTab === 'plasticity'">
                Plasticity (MFT ↑) vs. Stability (BWT ↑) — {{ activeBackboneObj.name }} · {{ activeMcitBenchmarkName }}
              </template>
              <template v-else>
                Continual Learning (MFN ↑) vs. General Retention ({{ activeBackboneObj.name }} · {{ activeMcitBenchmarkName }})
              </template>
            </h2>
            <p class="card-sub">
              <template v-if="chartTab === 'plasticity'">
                Upper-right is better (high new-task accuracy with minimal backward forgetting). Dashed line traces the Pareto frontier across verified v4.0.0 runs.
              </template>
              <template v-else>
                Upper-right is better (high continual MFN while preserving general-capability Norm. Avg). Dashed blue traces the Pareto frontier; dashed gray marks the Zero-Shot base model.
              </template>
            </p>
          </div>
          <div class="chart-tabs">
            <button
              type="button"
              class="chip-btn"
              :class="{ 'is-selected': chartTab === 'plasticity' }"
              @click="chartTab = 'plasticity'"
            >
              Plasticity vs. Stability ({{ plasticityPlot.points.length }})
            </button>
            <button
              type="button"
              class="chip-btn"
              :class="{ 'is-selected': chartTab === 'retention' }"
              @click="chartTab = 'retention'"
            >
              MCIT vs. General ({{ dualAxisPoints.length }})
            </button>
          </div>
        </div>

        <!-- Stability-Plasticity SVG -->
        <template v-if="chartTab === 'plasticity'">
          <div v-if="plasticityPlot.points.length > 0" class="plot-legend">
            <span v-for="(color, cat) in CATEGORY_COLORS" :key="cat" class="legend-item">
              <span class="legend-dot" :style="{ backgroundColor: color }" />
              <span>{{ cat }}</span>
            </span>
            <span class="legend-item">
              <span class="legend-line" />
              <span>Pareto Frontier</span>
            </span>
          </div>

          <svg class="tradeoff-svg" viewBox="0 0 760 280" role="img" aria-label="Plasticity versus stability continual learning scatter plot">
            <rect :x="PLOT_LEFT" :y="PLOT_TOP" :width="PLOT_W" :height="PLOT_H" rx="6" class="plot-bg" />

            <template v-if="plasticityPlot.points.length > 0">
              <!-- Horizontal grid & Y ticks -->
              <g v-for="yt in plasticityPlot.yTicks" :key="`y-${yt.val}`">
                <line :x1="PLOT_LEFT" :y1="yt.pos" :x2="PLOT_RIGHT" :y2="yt.pos" class="plot-grid" />
                <text :x="PLOT_LEFT - 10" :y="yt.pos + 3.5" text-anchor="end" class="plot-tick">{{ yt.val.toFixed(0) }}</text>
              </g>
              <!-- Vertical grid & X ticks -->
              <g v-for="xt in plasticityPlot.xTicks" :key="`x-${xt.val}`">
                <line :x1="xt.pos" :y1="PLOT_TOP" :x2="xt.pos" :y2="PLOT_BOTTOM" :class="xt.val === 0 ? 'plot-zero-line' : 'plot-grid'" />
                <text :x="xt.pos" :y="PLOT_BOTTOM + 17" text-anchor="middle" class="plot-tick">{{ xt.val }}</text>
              </g>

              <!-- Pareto polyline -->
              <polyline
                v-if="plasticityPlot.paretoPolyline"
                :points="plasticityPlot.paretoPolyline"
                class="pareto-line"
              />

              <!-- Leader lines & points -->
              <g v-for="pt in plasticityPlot.points" :key="pt.id">
                <line
                  v-if="pt.needsLeader"
                  :x1="pt.cx"
                  :y1="pt.cy"
                  :x2="pt.lx + (pt.anchor === 'start' ? -2 : pt.anchor === 'end' ? 2 : 0)"
                  :y2="pt.ly - 3"
                  class="leader-line"
                />
                <circle
                  :cx="pt.cx"
                  :cy="pt.cy"
                  :r="pt.isPareto ? 6.5 : 5"
                  :fill="pt.color"
                  class="plot-dot-colored"
                  :class="{ 'plot-dot-pareto': pt.isPareto }"
                >
                  <title>{{ pt.name }} ({{ pt.category }}): MFT {{ pt.mft.toFixed(2) }}, MFN {{ pt.mfn.toFixed(2) }}, MAA {{ pt.maa !== null ? pt.maa.toFixed(2) : '—' }}, BWT {{ pt.bwt.toFixed(2) }}</title>
                </circle>
                <text
                  :x="pt.lx"
                  :y="pt.ly"
                  :text-anchor="pt.anchor"
                  class="plot-dot-label"
                  :class="{ 'plot-dot-label--pareto': pt.isPareto }"
                >
                  {{ pt.plotLabel }}
                </text>
              </g>
            </template>

            <g v-else>
              <text x="400" y="122" text-anchor="middle" class="plot-empty-title">Awaiting Verified Runs for {{ activeBackboneObj.name }} · {{ activeMcitBenchmarkName }}</text>
              <text x="400" y="144" text-anchor="middle" class="plot-empty-sub">
                Switch to LLaVA-1.5-7B or InternVL-Chat-7B on UCIT / MLLM-DCL to inspect 68 live v4.0.0 runs.
              </text>
            </g>

            <text x="400" y="266" text-anchor="middle" class="plot-axis">Stability — Backward Transfer (BWT ↑, closer to 0 is less forgetting)</text>
            <text x="20" y="126" text-anchor="middle" transform="rotate(-90 20 126)" class="plot-axis">Plasticity — Mean First-Task Acc (MFT ↑)</text>
          </svg>
        </template>

        <!-- Dual-Axis Retention SVG -->
        <template v-else>
          <div v-if="retentionPlot.points.length > 0" class="plot-legend">
            <span v-for="(color, cat) in CATEGORY_COLORS" :key="cat" class="legend-item">
              <span class="legend-dot" :style="{ backgroundColor: color }" />
              <span>{{ cat }}</span>
            </span>
            <span class="legend-item">
              <span class="legend-line" />
              <span>Pareto Frontier</span>
            </span>
            <span v-if="retentionPlot.zeroShotAvg !== null" class="legend-item">
              <span class="legend-line legend-line--base" />
              <span>Zero-Shot Base ({{ retentionPlot.zeroShotAvg.toFixed(2) }}%)</span>
            </span>
          </div>

          <svg class="tradeoff-svg" viewBox="0 0 760 280" role="img" aria-label="Dual-axis continual learning versus general retention scatter plot">
            <rect :x="PLOT_LEFT" :y="PLOT_TOP" :width="PLOT_W" :height="PLOT_H" rx="6" class="plot-bg" />

            <template v-if="retentionPlot.points.length > 0">
              <g v-for="yt in retentionPlot.yTicks" :key="`ry-${yt.val}`">
                <line :x1="PLOT_LEFT" :y1="yt.pos" :x2="PLOT_RIGHT" :y2="yt.pos" class="plot-grid" />
                <text :x="PLOT_LEFT - 10" :y="yt.pos + 3.5" text-anchor="end" class="plot-tick">{{ yt.val.toFixed(0) }}</text>
              </g>
              <g v-for="xt in retentionPlot.xTicks" :key="`rx-${xt.val}`">
                <line :x1="xt.pos" :y1="PLOT_TOP" :x2="xt.pos" :y2="PLOT_BOTTOM" class="plot-grid" />
                <text :x="xt.pos" :y="PLOT_BOTTOM + 17" text-anchor="middle" class="plot-tick">{{ xt.val }}</text>
              </g>

              <line
                v-if="retentionPlot.zeroShotY !== null"
                :x1="PLOT_LEFT"
                :y1="retentionPlot.zeroShotY"
                :x2="PLOT_RIGHT"
                :y2="retentionPlot.zeroShotY"
                class="plot-zero-line"
              />

              <polyline
                v-if="retentionPlot.paretoPolyline"
                :points="retentionPlot.paretoPolyline"
                class="pareto-line"
              />

              <g v-for="pt in retentionPlot.points" :key="pt.id">
                <line
                  v-if="pt.needsLeader"
                  :x1="pt.cx"
                  :y1="pt.cy"
                  :x2="pt.lx + (pt.anchor === 'start' ? -2 : pt.anchor === 'end' ? 2 : 0)"
                  :y2="pt.ly - 3"
                  class="leader-line"
                />
                <circle
                  :cx="pt.cx"
                  :cy="pt.cy"
                  :r="pt.isPareto ? 6.5 : 5"
                  :fill="pt.color"
                  class="plot-dot-colored"
                  :class="{ 'plot-dot-pareto': pt.isPareto }"
                >
                  <title>{{ pt.name }} ({{ pt.category }}): MFN {{ pt.mfn.toFixed(2) }}, General Norm. Avg {{ pt.genAvg.toFixed(2) }}% (POPE {{ pt.pope !== null ? pt.pope.toFixed(2) : '—' }}, MME {{ pt.mme !== null ? pt.mme.toFixed(1) : '—' }}, MMB {{ pt.mmbench !== null ? pt.mmbench.toFixed(2) : '—' }}, SEED {{ pt.seed !== null ? pt.seed.toFixed(2) : '—' }})</title>
                </circle>
                <text
                  :x="pt.lx"
                  :y="pt.ly"
                  :text-anchor="pt.anchor"
                  class="plot-dot-label"
                  :class="{ 'plot-dot-label--pareto': pt.isPareto }"
                >
                  {{ pt.plotLabel }}
                </text>
              </g>
            </template>

            <g v-else>
              <text x="400" y="122" text-anchor="middle" class="plot-empty-title">Awaiting General Suite Evaluation Sync</text>
              <text x="400" y="144" text-anchor="middle" class="plot-empty-sub">
                Switch to LLaVA-1.5-7B or InternVL-Chat-7B on UCIT / MLLM-DCL to inspect 68 live general retention runs.
              </text>
            </g>

            <text x="400" y="266" text-anchor="middle" class="plot-axis">Continual Learning — Mean Final Accuracy on {{ activeMcitBenchmarkName }} (MFN ↑)</text>
            <text x="20" y="126" text-anchor="middle" transform="rotate(-90 20 126)" class="plot-axis">General Retention — Norm. Avg (% ↑)</text>
          </svg>
        </template>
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
python3 scripts/sync_results.py --general path/to/general_scores.json --backbone llava --source-benchmark ucit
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
  min-width: 245px;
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
  margin-top: 0.2rem;
  font-size: 0.75rem;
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

.seg-tag--live {
  background: rgba(16, 185, 129, 0.14);
  color: #047857;
  font-weight: 700;
}

.dark .seg-tag--live {
  color: #34d399;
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

.protocol-section {
  margin-top: 1.05rem;
}

.protocol-card {
  background: var(--mcit-surface-alt);
  border: 1px solid var(--mcit-border);
  border-left: 4px solid #d97706;
  border-radius: 10px;
  padding: 0.8rem 1.1rem;
}

.protocol-summary {
  list-style: none;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.65rem;
  cursor: pointer;
}

.protocol-summary::-webkit-details-marker {
  display: none;
}

.protocol-summary-main {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.6rem;
  flex: 1 1 520px;
}

.protocol-headline {
  font-size: 0.85rem;
  color: var(--vp-c-text-1);
  line-height: 1.48;
}

.protocol-toggle-hint {
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--vp-c-brand-1);
  white-space: nowrap;
}

.protocol-body {
  margin-top: 0.85rem;
  padding-top: 0.8rem;
  border-top: 1px solid var(--mcit-border);
}

.protocol-disclaimer {
  margin: 0 0 0.85rem;
  font-size: 0.82rem;
  color: var(--mcit-text-muted);
  line-height: 1.55;
}

.protocol-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
  gap: 0.75rem;
}

.protocol-item {
  background: var(--mcit-surface);
  border: 1px solid var(--mcit-border);
  border-radius: 8px;
  padding: 0.75rem 0.9rem;
}

.protocol-item-title {
  font-size: 0.8rem;
  font-weight: 700;
  color: var(--mcit-navy);
  margin-bottom: 0.4rem;
}

.protocol-item ul {
  margin: 0;
  padding-left: 1.1rem;
  font-size: 0.78rem;
  line-height: 1.52;
  color: var(--mcit-text-muted);
}

.protocol-item li + li {
  margin-top: 0.25rem;
}

.sortable {
  cursor: pointer;
  user-select: none;
  white-space: nowrap;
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

.method-star {
  color: var(--vp-c-brand-1);
  margin-left: 1px;
  cursor: help;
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

.ref-row td {
  background: var(--mcit-surface-alt);
}

.ref-row--sep td {
  border-bottom: 2px solid var(--mcit-border);
}

.ref-dash {
  color: var(--mcit-text-muted);
  font-size: 0.8rem;
}

.delta-chip {
  display: inline-block;
  margin-left: 0.3rem;
  padding: 0.06rem 0.32rem;
  border-radius: 5px;
  font-size: 0.7rem;
  font-weight: 600;
  text-decoration: none;
  vertical-align: middle;
}

.delta-pos {
  background: rgba(16, 185, 129, 0.14);
  color: #047857;
}

.delta-mid {
  background: rgba(245, 158, 11, 0.14);
  color: #b45309;
}

.delta-neg {
  background: rgba(239, 68, 68, 0.14);
  color: #b91c1c;
}

.dark .delta-pos {
  color: #34d399;
}

.dark .delta-mid {
  color: #fbbf24;
}

.dark .delta-neg {
  color: #f87171;
}

.gen-breakdown-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 0.65rem;
  margin-top: 0.8rem;
}

.gen-breakdown-card {
  background: var(--mcit-surface);
  border: 1px solid var(--mcit-border);
  border-radius: 8px;
  padding: 0.65rem 0.8rem;
}

.gen-breakdown-label {
  font-size: 0.74rem;
  font-weight: 600;
  color: var(--mcit-text-muted);
}

.gen-breakdown-val {
  margin-top: 0.25rem;
  font-size: 0.96rem;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  color: var(--vp-c-text-1);
}

.gen-breakdown-sub {
  margin-top: 0.25rem;
  font-size: 0.73rem;
  color: var(--mcit-text-muted);
  font-variant-numeric: tabular-nums;
}

.legend-line--base {
  border-top-color: var(--mcit-text-muted);
  border-top-style: dotted;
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

.drawer-note {
  margin-top: 0.65rem;
  padding: 0.5rem 0.75rem;
  border-radius: 8px;
  background: rgba(59, 130, 246, 0.08);
  border: 1px solid rgba(59, 130, 246, 0.24);
  font-size: 0.8rem;
  color: var(--vp-c-text-1);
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
  margin-top: 0.85rem;
  overflow-x: auto;
}

.matrix-caption {
  font-size: 0.8rem;
  color: var(--mcit-text-muted);
  margin-bottom: 0.45rem;
}

.matrix-pending-note {
  padding: 0.65rem 0.85rem;
  border-radius: 8px;
  border: 1px dashed var(--mcit-border);
  background: var(--mcit-surface);
  font-size: 0.8rem;
  color: var(--mcit-text-muted);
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

.matrix-diag {
  font-weight: 700;
}

.view-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  margin-bottom: 0.85rem;
}

.view-toolbar-sort {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.55rem;
}

.matrix-gallery {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(490px, 1fr));
  gap: 1rem;
}

.matrix-card {
  background: var(--mcit-surface);
  border: 1px solid var(--mcit-border);
  border-radius: 10px;
  padding: 0.85rem 0.95rem;
  overflow: hidden;
}

.matrix-card-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.65rem;
}

.matrix-card-title {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem;
}

.matrix-rank {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 26px;
  padding: 0.1rem 0.35rem;
  border-radius: 6px;
  background: var(--mcit-surface-alt);
  border: 1px solid var(--mcit-border);
  font-size: 0.74rem;
  font-weight: 700;
  color: var(--mcit-navy);
}

.matrix-card-metrics {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
}

.matrix-metric-chip {
  padding: 0.14rem 0.42rem;
  border-radius: 6px;
  background: var(--mcit-surface-alt);
  border: 1px solid var(--mcit-border);
  font-size: 0.74rem;
  font-variant-numeric: tabular-nums;
  color: var(--vp-c-text-1);
}

.matrix-card-body {
  overflow-x: auto;
}

.matrix-grid--compact {
  width: 100%;
  font-size: 0.74rem;
}

.matrix-grid--compact th,
.matrix-grid--compact td {
  padding: 0.3rem 0.4rem;
  min-width: 56px;
}

@media (max-width: 640px) {
  .matrix-gallery {
    grid-template-columns: 1fr;
  }
}

.table-footnote {
  margin: 0.75rem 0 0;
  font-size: 0.8rem;
  color: var(--mcit-text-muted);
  line-height: 1.55;
}

.chart-head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 0.85rem;
  margin-bottom: 0.85rem;
}

.chart-tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
}

.plot-legend {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.95rem;
  margin-bottom: 0.55rem;
  font-size: 0.78rem;
  color: var(--mcit-text-muted);
}

.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 0.38rem;
}

.legend-dot {
  width: 9px;
  height: 9px;
  border-radius: 999px;
  display: inline-block;
}

.legend-line {
  width: 18px;
  border-top: 2px dashed var(--vp-c-brand-1);
  display: inline-block;
}

.card-h2 {
  margin: 0.4rem 0 0;
  font-size: 1.18rem;
  font-weight: 700;
}

.card-sub {
  margin: 0.3rem 0 0;
  font-size: 0.87rem;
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

.plot-zero-line {
  stroke: var(--mcit-text-muted);
  stroke-width: 1.2;
  stroke-dasharray: 3 3;
  opacity: 0.65;
}

.plot-tick {
  fill: var(--mcit-text-muted);
  font-size: 10.5px;
  font-variant-numeric: tabular-nums;
}

.plot-axis {
  fill: var(--mcit-text-muted);
  font-size: 11.5px;
  font-weight: 600;
}

.pareto-line {
  fill: none;
  stroke: var(--vp-c-brand-1);
  stroke-width: 1.8;
  stroke-dasharray: 5 4;
  opacity: 0.8;
}

.leader-line {
  stroke: var(--mcit-text-muted);
  stroke-width: 0.8;
  opacity: 0.55;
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

.plot-dot-colored {
  stroke: #ffffff;
  stroke-width: 1.5;
  cursor: pointer;
}

.plot-dot-pareto {
  stroke: var(--mcit-navy);
  stroke-width: 2;
}

.plot-dot-label {
  fill: var(--vp-c-text-1);
  font-size: 10px;
  font-weight: 500;
  paint-order: stroke;
  stroke: var(--mcit-surface-alt);
  stroke-width: 3px;
  stroke-linejoin: round;
}

.plot-dot-label--pareto {
  font-weight: 700;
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
