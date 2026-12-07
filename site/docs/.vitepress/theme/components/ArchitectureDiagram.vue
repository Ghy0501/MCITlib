<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2025-2026 MCITlib authors -->
<script setup lang="ts">
import { computed, ref } from 'vue'
import { withBase } from 'vitepress'

type LayerKey = 'cli' | 'backbone' | 'method' | 'benchmark' | 'infra'

const activeLayer = ref<LayerKey>('method')

const details: Record<LayerKey, { badge: string; title: string; summary: string; link: string; linkLabel: string }> = {
  cli: {
    badge: 'Orchestration Entry',
    title: 'Unified Command-Line Interface (mcitlib)',
    summary: 'Nine consistent subcommands (list, config, doctor, smoke, train, eval, metrics, efficiency, report) drive every method, backbone, and benchmark without bespoke shell forks.',
    link: '/guide/public-start.html',
    linkLabel: 'Quick Start Guide'
  },
  backbone: {
    badge: 'Backbone & Runtime Pool',
    title: '4 Image/Video Backbones Across 6 Isolated Envs',
    summary: 'BackboneAdapter wraps LLaVA-1.5-7B, InternVL-Chat-7B, Video-LLaVA-7B, and VideoLLaMA2-7B with pinned third_party/ snapshots, video source recipes, and envs/ profiles.',
    link: '/guide/video-runtime.html',
    linkLabel: 'Runtime & Backbones'
  },
  method: {
    badge: 'Continual Method Pool',
    title: '17 Registered Continual Learning Methods',
    summary: 'ContinualMethod plugins share unified MoE/LoRA tuners and registry hooks across Direct & Replay (2), Subspace (5), MoE (7), and Prompt/Merge (3).',
    link: '/ecosystem.html',
    linkLabel: 'Explore All 17 Methods'
  },
  benchmark: {
    badge: 'Benchmark & Eval Pool',
    title: 'Dual-Axis Continual & General Evaluation',
    summary: 'Evaluates 4 MCIT benchmarks (UCIT, MLLM-DCL, MLLM-ACL, CL-VISTA) via MFT/MFN/MAA/BWT + efficiency telemetry, alongside 2 general suites (4 image + 5 video benchmarks).',
    link: '/leaderboard.html',
    linkLabel: 'Open Leaderboard'
  },
  infra: {
    badge: 'Configuration & QA',
    title: 'Layered YAML, GPU Scaling & Automated Verification',
    summary: 'PathResolver isolates paths.yaml and video node bindings, --gpus rescales batch accumulation deterministically, and CI runs pytest, ruff, SPDX, and SHA-256 manifest checks.',
    link: '/guide/configuration.html',
    linkLabel: 'Configuration & CI'
  }
}

const current = computed(() => details[activeLayer.value])
</script>

<template>
  <div class="arch-card">
    <svg
      class="arch-svg"
      viewBox="0 0 920 356"
      role="img"
      aria-label="MCITlib modular three-layer software architecture"
    >
      <defs>
        <marker id="arrow-navy" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8 5 L 0 8.5 z" class="arrow-fill-navy" />
        </marker>
        <marker id="arrow-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8 5 L 0 8.5 z" class="arrow-fill-blue" />
        </marker>
        <marker id="arrow-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8 5 L 0 8.5 z" class="arrow-fill-green" />
        </marker>
        <marker id="arrow-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8 5 L 0 8.5 z" class="arrow-fill-slate" />
        </marker>
      </defs>

      <!-- Top CLI Band -->
      <g
        class="layer-group"
        :class="{ 'is-active': activeLayer === 'cli' }"
        tabindex="0"
        @mouseenter="activeLayer = 'cli'"
        @focus="activeLayer = 'cli'"
        @click="activeLayer = 'cli'"
      >
        <rect x="16" y="10" width="888" height="66" rx="10" class="band-rect" />
        <text x="460" y="30" text-anchor="middle" class="band-title">Unified Command-Line Interface (mcitlib)</text>
        <g transform="translate(30, 40)">
          <rect x="0" y="0" width="84" height="26" rx="5" class="pill-slate" />
          <text x="42" y="17" text-anchor="middle" class="pill-mono">list</text>
          <rect x="95" y="0" width="88" height="26" rx="5" class="pill-slate" />
          <text x="139" y="17" text-anchor="middle" class="pill-mono">config</text>
          <rect x="194" y="0" width="88" height="26" rx="5" class="pill-slate" />
          <text x="238" y="17" text-anchor="middle" class="pill-mono">doctor</text>
          <rect x="293" y="0" width="84" height="26" rx="5" class="pill-slate" />
          <text x="335" y="17" text-anchor="middle" class="pill-mono">smoke</text>
          <rect x="388" y="0" width="84" height="26" rx="5" class="pill-slate" />
          <text x="430" y="17" text-anchor="middle" class="pill-mono">train</text>
          <rect x="483" y="0" width="80" height="26" rx="5" class="pill-slate" />
          <text x="523" y="17" text-anchor="middle" class="pill-mono">eval</text>
          <rect x="574" y="0" width="90" height="26" rx="5" class="pill-slate" />
          <text x="619" y="17" text-anchor="middle" class="pill-mono">metrics</text>
          <rect x="675" y="0" width="96" height="26" rx="5" class="pill-slate" />
          <text x="723" y="17" text-anchor="middle" class="pill-mono">efficiency</text>
          <rect x="782" y="0" width="78" height="26" rx="5" class="pill-slate" />
          <text x="821" y="17" text-anchor="middle" class="pill-mono">report</text>
        </g>
      </g>

      <!-- Arrows Top -> Middle -->
      <line x1="150" y1="76" x2="150" y2="96" class="conn-navy" marker-end="url(#arrow-navy)" />
      <line x1="460" y1="76" x2="460" y2="96" class="conn-navy" marker-end="url(#arrow-navy)" />
      <line x1="770" y1="76" x2="770" y2="96" class="conn-navy" marker-end="url(#arrow-navy)" />

      <!-- Middle Left: Backbone & Runtime Pool -->
      <g
        class="layer-group"
        :class="{ 'is-active': activeLayer === 'backbone' }"
        tabindex="0"
        @mouseenter="activeLayer = 'backbone'"
        @focus="activeLayer = 'backbone'"
        @click="activeLayer = 'backbone'"
      >
        <rect x="16" y="98" width="268" height="162" rx="10" class="pool-blue" />
        <text x="150" y="119" text-anchor="middle" class="pool-title-blue">Backbone &amp; Runtime Pool (4)</text>
        <rect x="28" y="128" width="244" height="24" rx="5" class="pill-blue" />
        <text x="150" y="144" text-anchor="middle" class="pill-text">BackboneAdapter Interface</text>
        <rect x="28" y="157" width="244" height="24" rx="5" class="pill-blue" />
        <text x="150" y="173" text-anchor="middle" class="pill-text"><tspan font-weight="700">Image:</tspan> LLaVA-1.5-7B, InternVL-7B</text>
        <rect x="28" y="186" width="244" height="24" rx="5" class="pill-blue" />
        <text x="150" y="202" text-anchor="middle" class="pill-text"><tspan font-weight="700">Video:</tspan> Video-LLaVA, VideoLLaMA2</text>
        <rect x="28" y="215" width="244" height="24" rx="5" class="pill-blue" />
        <text x="150" y="231" text-anchor="middle" class="pill-text">6 Isolated Dependency Profiles</text>
        <text x="150" y="253" text-anchor="middle" class="pool-foot">Pinned third_party/ + envs/</text>
      </g>

      <!-- Middle Center: Continual Method Pool -->
      <g
        class="layer-group"
        :class="{ 'is-active': activeLayer === 'method' }"
        tabindex="0"
        @mouseenter="activeLayer = 'method'"
        @focus="activeLayer = 'method'"
        @click="activeLayer = 'method'"
      >
        <rect x="322" y="98" width="276" height="162" rx="10" class="pool-amber" />
        <text x="460" y="119" text-anchor="middle" class="pool-title-amber">Continual Method Pool (17)</text>
        <rect x="334" y="128" width="252" height="24" rx="5" class="pill-amber" />
        <text x="460" y="144" text-anchor="middle" class="pill-text">ContinualMethod Registry</text>
        <rect x="334" y="157" width="252" height="24" rx="5" class="pill-amber" />
        <text x="460" y="173" text-anchor="middle" class="pill-text">Direct &amp; Replay (2) | Subspace (5)</text>
        <rect x="334" y="186" width="252" height="24" rx="5" class="pill-amber" />
        <text x="460" y="202" text-anchor="middle" class="pill-text">MoE &amp; Routing (7) | Prompt/Merge (3)</text>
        <rect x="334" y="215" width="252" height="24" rx="5" class="pill-amber" />
        <text x="460" y="231" text-anchor="middle" class="pill-text">Shared PEFT Tuners &amp; Hooks</text>
        <text x="460" y="253" text-anchor="middle" class="pool-foot">mcitlib/methods/ + tuners/</text>
      </g>

      <!-- Middle Right: Benchmark & Evaluation Pool -->
      <g
        class="layer-group"
        :class="{ 'is-active': activeLayer === 'benchmark' }"
        tabindex="0"
        @mouseenter="activeLayer = 'benchmark'"
        @focus="activeLayer = 'benchmark'"
        @click="activeLayer = 'benchmark'"
      >
        <rect x="636" y="98" width="268" height="162" rx="10" class="pool-green" />
        <text x="770" y="119" text-anchor="middle" class="pool-title-green">Benchmark &amp; Evaluation Pool</text>
        <rect x="648" y="128" width="244" height="24" rx="5" class="pill-green" />
        <text x="770" y="144" text-anchor="middle" class="pill-text"><tspan font-weight="700">MCIT (4):</tspan> UCIT, DCL, ACL, CL-VISTA</text>
        <rect x="648" y="157" width="244" height="24" rx="5" class="pill-green" />
        <text x="770" y="173" text-anchor="middle" class="pill-text"><tspan font-weight="700">Gen. Img (4):</tspan> POPE, MME, MMB, SEED</text>
        <rect x="648" y="186" width="244" height="24" rx="5" class="pill-green" />
        <text x="770" y="202" text-anchor="middle" class="pill-text"><tspan font-weight="700">Gen. Vid (5):</tspan> MVBench, NExT-QA, ...</text>
        <rect x="648" y="215" width="244" height="24" rx="5" class="pill-green" />
        <text x="770" y="231" text-anchor="middle" class="pill-text">MFT, MFN, MAA, BWT + Efficiency</text>
        <text x="770" y="253" text-anchor="middle" class="pool-foot">Dual-axis reproducible scoring</text>
      </g>

      <!-- Inter-column Arrows -->
      <line x1="284" y1="179" x2="320" y2="179" class="conn-blue" marker-end="url(#arrow-blue)" />
      <text x="303" y="171" text-anchor="middle" class="arrow-label">Adapt</text>

      <line x1="598" y1="179" x2="634" y2="179" class="conn-green" marker-end="url(#arrow-green)" />
      <text x="617" y="171" text-anchor="middle" class="arrow-label">Eval</text>

      <!-- Arrows Bottom -> Middle -->
      <line x1="150" y1="284" x2="150" y2="262" class="conn-slate" marker-end="url(#arrow-slate)" />
      <line x1="460" y1="284" x2="460" y2="262" class="conn-slate" marker-end="url(#arrow-slate)" />
      <line x1="770" y1="284" x2="770" y2="262" class="conn-slate" marker-end="url(#arrow-slate)" />

      <!-- Bottom Infrastructure Band -->
      <g
        class="layer-group"
        :class="{ 'is-active': activeLayer === 'infra' }"
        tabindex="0"
        @mouseenter="activeLayer = 'infra'"
        @focus="activeLayer = 'infra'"
        @click="activeLayer = 'infra'"
      >
        <rect x="16" y="284" width="888" height="62" rx="10" class="band-rect" />
        <g transform="translate(36, 293)">
          <rect x="0" y="0" width="268" height="26" rx="5" class="pill-slate" />
          <text x="134" y="17" text-anchor="middle" class="pill-text">Layered YAML &amp; PathResolver</text>
          <rect x="290" y="0" width="268" height="26" rx="5" class="pill-slate" />
          <text x="424" y="17" text-anchor="middle" class="pill-text">--gpus Batch Scaling &amp; --resume</text>
          <rect x="580" y="0" width="268" height="26" rx="5" class="pill-slate" />
          <text x="714" y="17" text-anchor="middle" class="pill-text">pytest, CI, SPDX &amp; SHA-256</text>
        </g>
        <text x="460" y="337" text-anchor="middle" class="band-title">Declarative Configuration, Scheduling &amp; Quality Assurance</text>
      </g>
    </svg>

    <div class="arch-callout">
      <div class="arch-callout-body">
        <span class="mcit-pill mcit-pill--blue">{{ current.badge }}</span>
        <strong>{{ current.title }}</strong>
        <span class="arch-callout-sep">—</span>
        <span class="arch-callout-text">{{ current.summary }}</span>
      </div>
      <a class="mcit-btn mcit-btn--sm" :href="withBase(current.link)">{{ current.linkLabel }} →</a>
    </div>
  </div>
</template>

<style scoped>
.arch-card {
  background: var(--mcit-surface);
  border: 1px solid var(--mcit-border);
  border-radius: 14px;
  padding: 1.15rem 1.25rem;
}

.arch-svg {
  width: 100%;
  height: auto;
  display: block;
}

.layer-group {
  cursor: pointer;
  outline: none;
}

.band-rect {
  fill: var(--mcit-surface-alt);
  stroke: #7a869a;
  stroke-width: 1.3;
  transition: stroke-width 0.16s ease, filter 0.16s ease;
}

.pool-blue {
  fill: var(--mcit-blue-bg);
  stroke: #5a8ac6;
  stroke-width: 1.4;
}

.pool-amber {
  fill: var(--mcit-amber-bg);
  stroke: #d4933b;
  stroke-width: 1.4;
}

.pool-green {
  fill: var(--mcit-green-bg);
  stroke: #4b9b73;
  stroke-width: 1.4;
}

.layer-group.is-active .band-rect,
.layer-group.is-active .pool-blue,
.layer-group.is-active .pool-amber,
.layer-group.is-active .pool-green {
  stroke-width: 2.3;
}

.pill-slate,
.pill-blue,
.pill-amber,
.pill-green {
  fill: var(--mcit-surface);
  stroke-width: 1.1;
}

.pill-slate {
  stroke: #7a869a;
}

.pill-blue {
  stroke: #5a8ac6;
}

.pill-amber {
  stroke: #d4933b;
}

.pill-green {
  stroke: #4b9b73;
}

.band-title {
  fill: var(--mcit-navy);
  font-size: 13px;
  font-weight: 700;
}

.pool-title-blue {
  fill: var(--mcit-blue);
  font-size: 13px;
  font-weight: 700;
}

.pool-title-amber {
  fill: var(--mcit-amber);
  font-size: 13px;
  font-weight: 700;
}

.pool-title-green {
  fill: var(--mcit-green);
  font-size: 13px;
  font-weight: 700;
}

.pill-text {
  fill: var(--vp-c-text-1);
  font-size: 11.5px;
  font-weight: 500;
}

.pill-mono {
  fill: var(--vp-c-text-1);
  font-family: var(--vp-font-family-mono);
  font-size: 11.3px;
  font-weight: 600;
}

.pool-foot {
  fill: var(--mcit-text-muted);
  font-family: var(--vp-font-family-mono);
  font-size: 10.2px;
  font-style: italic;
}

.conn-navy {
  stroke: var(--mcit-navy);
  stroke-width: 1.7;
}

.conn-blue {
  stroke: var(--mcit-blue);
  stroke-width: 1.7;
}

.conn-green {
  stroke: var(--mcit-green);
  stroke-width: 1.7;
}

.conn-slate {
  stroke: var(--mcit-slate);
  stroke-width: 1.6;
}

.arrow-fill-navy {
  fill: var(--mcit-navy);
}

.arrow-fill-blue {
  fill: var(--mcit-blue);
}

.arrow-fill-green {
  fill: var(--mcit-green);
}

.arrow-fill-slate {
  fill: var(--mcit-slate);
}

.arrow-label {
  fill: var(--mcit-navy);
  font-size: 11px;
  font-weight: 700;
}

.arch-callout {
  margin-top: 0.9rem;
  padding: 0.75rem 0.95rem;
  border-radius: 10px;
  background: var(--mcit-surface-alt);
  border: 1px solid var(--mcit-border);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
}

.arch-callout-body {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.88rem;
  color: var(--vp-c-text-1);
}

.arch-callout-sep {
  color: var(--mcit-text-muted);
}

.arch-callout-text {
  color: var(--mcit-text-muted);
}
</style>
