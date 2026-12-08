// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 MCITlib authors
import { defineConfig } from 'vitepress'

const faviconSvg = `data:image/svg+xml,${encodeURIComponent(
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="7" fill="#1B365D"/><rect x="5" y="10" width="6" height="12" rx="2" fill="#5A8AC6"/><rect x="13" y="10" width="6" height="12" rx="2" fill="#D4933B"/><rect x="21" y="10" width="6" height="12" rx="2" fill="#4B9B73"/></svg>`
)}`

export default defineConfig({
  base: process.env.SITE_BASE || '/MCITlib/',
  title: 'MCITlib',
  description: 'Multimodal Continual Instruction Tuning Library and Benchmark',
  cleanUrls: false,
  ignoreDeadLinks: false,
  lastUpdated: true,

  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: faviconSvg }],
    ['meta', { name: 'theme-color', content: '#1B365D' }],
    ['meta', { property: 'og:title', content: 'MCITlib: Multimodal Continual Instruction Tuning Library & Benchmark' }],
    ['meta', { property: 'og:description', content: 'Apache-2.0 PyTorch library and dual-axis benchmark suite across 17 CL methods, 4 image and video MLLMs, 4 MCIT benchmarks, and 2 general evaluation suites.' }]
  ],

  themeConfig: {
    siteTitle: 'MCITlib',
    nav: [
      { text: 'Home', link: '/' },
      { text: 'Leaderboard', link: '/leaderboard' },
      { text: 'Ecosystem', link: '/ecosystem' },
      { text: 'Docs', link: '/guide/' },
      { text: 'arXiv', link: 'https://arxiv.org/abs/2508.07307' }
    ],

    sidebar: {
      '/guide/': [
        {
          text: 'User Guides',
          collapsed: false,
          items: [
            { text: 'Documentation Index', link: '/guide/' },
            { text: 'CLI Reference', link: '/guide/cli-reference' },
            { text: 'Public Quick Start', link: '/guide/public-start' },
            { text: 'Benchmark Inputs', link: '/guide/benchmark-inputs' },
            { text: 'First Score (Images)', link: '/guide/first-score-images' },
            { text: 'First Score (Video)', link: '/guide/first-score-video' },
            { text: 'Video Runtime & General Video', link: '/guide/video-runtime' },
            { text: 'Video Dependencies', link: '/guide/video-dependencies' },
            { text: 'InternVL Guide', link: '/guide/internvl' },
            { text: 'Configuration & GPU Scaling', link: '/guide/configuration' },
            { text: 'Troubleshooting', link: '/guide/troubleshooting' }
          ]
        },
        {
          text: 'Method Notes & Protocols',
          collapsed: false,
          items: [
            { text: 'Implementation Contract', link: '/guide/llava_implementation' },
            { text: 'Image Training Entry Behavior', link: '/guide/training_entry_repairs' },
            { text: 'PCLR', link: '/guide/pclr' },
            { text: 'SAME & SiGMA Provenance', link: '/guide/same_sigma_provenance' },
            { text: 'Octopus', link: '/guide/octopus' },
            { text: 'DGG', link: '/guide/dgg' },
            { text: 'MR-LoRA Routed Evaluation', link: '/guide/configuration#mr-lora-routed-image-evaluation' }
          ]
        },
        {
          text: 'Development & Reporting',
          collapsed: false,
          items: [
            { text: 'Porting Methods & Backbones', link: '/guide/backbone-baseline-porting' },
            { text: 'CI & Testing', link: '/guide/ci' },
            { text: 'Run Reports & Profiles', link: '/guide/reports' }
          ]
        }
      ]
    },

    search: {
      provider: 'local'
    },

    socialLinks: [
      { icon: 'github', link: 'https://github.com/Ghy0501/MCITlib' }
    ],

    footer: {
      message: 'Released under the Apache License 2.0.',
      copyright: 'Copyright © 2025–2026 MCITlib Authors'
    }
  }
})
