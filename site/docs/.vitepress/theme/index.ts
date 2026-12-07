// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 MCITlib authors
import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import ArchitectureDiagram from './components/ArchitectureDiagram.vue'
import EcosystemCatalog from './components/EcosystemCatalog.vue'
import HomeLanding from './components/HomeLanding.vue'
import LeaderboardView from './components/LeaderboardView.vue'
import './style.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('ArchitectureDiagram', ArchitectureDiagram)
    app.component('EcosystemCatalog', EcosystemCatalog)
    app.component('HomeLanding', HomeLanding)
    app.component('LeaderboardView', LeaderboardView)
  }
} satisfies Theme
