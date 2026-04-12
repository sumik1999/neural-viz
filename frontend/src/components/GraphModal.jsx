import React from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { X } from 'lucide-react'

function LineChart({ data, lines, title, xLabel, yLabel, width = 500, height = 300 }) {
  if (!data || !lines || lines.length === 0) return null

  const allX = lines.flatMap((l) => l.values.map((_, i) => i))
  const allY = lines.flatMap((l) => l.values)
  const maxY = Math.max(...allY, 1) * 1.1
  const minY = Math.min(0, Math.min(...allY) * 0.9)
  const maxYRange = maxY - minY || 1
  const nPts = lines[0]?.values.length || 0
  const pad = 40
  const plotW = width - pad * 2
  const plotH = height - pad * 2

  const toX = (i) => pad + (nPts > 1 ? (i / (nPts - 1)) * plotW : plotW / 2)
  const toY = (v) => pad + plotH - ((v - minY) / maxYRange) * plotH

  return (
    <div className="glass-panel p-4 rounded-xl">
      <h4 className="text-xs uppercase font-bold text-outline tracking-widest mb-3">{title}</h4>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full" style={{ maxHeight: height }}>
        <line x1={pad} y1={pad} x2={pad} y2={height - pad} stroke="#40485d" strokeWidth="0.5" />
        <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} stroke="#40485d" strokeWidth="0.5" />
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const y = pad + plotH * (1 - f)
          const val = minY + maxYRange * f
          return (
            <g key={f}>
              <line x1={pad} y1={y} x2={width - pad} y2={y} stroke="#40485d" strokeWidth="0.3" strokeDasharray="2,2" />
              <text x={pad - 4} y={y + 3} textAnchor="end" fill="#dee5ff" fontSize="8">{val.toFixed(1)}</text>
            </g>
          )
        })}
        {lines.map((line, li) => {
          if (line.values.length < 2) return null
          const pts = line.values.map((v, i) => `${toX(i)},${toY(v)}`).join(' ')
          return (
            <g key={li}>
              <polyline fill="none" stroke={line.color} strokeWidth="2" points={pts} strokeDasharray={line.dashed ? '6,3' : 'none'} />
              {line.values.map((v, i) => (
                <circle key={i} cx={toX(i)} cy={toY(v)} r="2.5" fill={line.color} />
              ))}
            </g>
          )
        })}
        <text x={width / 2} y={height - 5} textAnchor="middle" fill="#dee5ff" fontSize="9">{xLabel}</text>
        <text x={10} y={height / 2} textAnchor="middle" fill="#dee5ff" fontSize="9" transform={`rotate(-90, 10, ${height / 2})`}>{yLabel}</text>
      </svg>
      <div className="flex gap-4 mt-2 justify-center flex-wrap">
        {lines.map((line, li) => (
          <div key={li} className="flex items-center gap-1.5 text-xs">
            <span className="w-3 h-0.5 rounded" style={{ backgroundColor: line.color, borderStyle: line.dashed ? 'dashed' : 'solid' }} />
            <span className="text-on-surface-variant">{line.label}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

function ErrorGraph({ graphData }) {
  const d = graphData?.error_graph
  if (!d) return <div className="text-on-surface-variant text-sm">No data</div>
  return (
    <LineChart
      title="Error (Train / Val / Test)"
      xLabel="Epoch"
      yLabel="Error (%)"
      lines={[
        { label: 'Train Error', values: d.train_errors, color: '#81ecff' },
        { label: 'Val Error', values: d.val_errors, color: '#aaffdc' },
        { label: 'Test Error', values: d.test_errors, color: '#ff716c', dashed: true },
      ]}
    />
  )
}

function AccuracyGraph({ graphData }) {
  const d = graphData?.accuracy_graph
  if (!d) return <div className="text-on-surface-variant text-sm">No data</div>
  return (
    <LineChart
      title="Accuracy (Train / Val / Test)"
      xLabel="Epoch"
      yLabel="Accuracy (%)"
      lines={[
        { label: 'Train Accuracy', values: d.train_accuracies, color: '#81ecff' },
        { label: 'Val Accuracy', values: d.val_accuracies, color: '#aaffdc' },
        { label: 'Test Accuracy', values: d.test_accuracies, color: '#ff716c', dashed: true },
      ]}
    />
  )
}

function StableRankLayerGraph({ graphData }) {
  const d = graphData?.stable_rank_per_layer
  if (!d) return <div className="text-on-surface-variant text-sm">No data</div>
  const colors = ['#81ecff', '#aaffdc', '#a68cff', '#ff716c', '#f9ab00', '#ff6fb5']
  const lines = Object.entries(d.layers).map(([key, vals], i) => ({
    label: `Layer ${key.replace('layer_', '')}`,
    values: vals,
    color: colors[i % colors.length],
  }))
  return (
    <LineChart
      title="Stable Rank per Layer"
      xLabel="Logged Steps (every 10 iters)"
      yLabel="Stable Rank"
      lines={lines}
      width={600}
      height={350}
    />
  )
}

function StableRankEpochsGraph({ graphData }) {
  const d = graphData?.stable_rank_over_epochs
  if (!d) return <div className="text-on-surface-variant text-sm">No data</div>
  return (
    <LineChart
      title="Overall Stable Rank over Training"
      xLabel="Logged Step (every 10 iters)"
      yLabel="Stable Rank"
      lines={[
        { label: 'Overall Stable Rank', values: d.values, color: '#a68cff' },
      ]}
      width={600}
      height={350}
    />
  )
}

const graphComponents = {
  error: { component: ErrorGraph, title: 'Error Analysis', subtitle: 'Training, Validation & Test Error' },
  accuracy: { component: AccuracyGraph, title: 'Accuracy Analysis', subtitle: 'Training, Validation & Test Accuracy' },
  sr_layer: { component: StableRankLayerGraph, title: 'Stable Rank per Layer', subtitle: 'Attention stable rank breakdown by layer' },
  sr_epochs: { component: StableRankEpochsGraph, title: 'Stable Rank over Steps', subtitle: 'Overall attention stable rank during training' },
}

function GraphModal({ isOpen, onClose, graphType, graphData, experimentTitle }) {
  const config = graphComponents[graphType]
  if (!config) return null

  const GraphComp = config.component

  return (
    <AnimatePresence>
      {isOpen && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.2 }}
          className="fixed inset-0 z-[100] flex items-center justify-center p-4 md:p-8"
          onClick={onClose}
        >
          <div className="absolute inset-0 bg-black/70 backdrop-blur-sm" />
          <motion.div
            initial={{ opacity: 0, scale: 0.9, y: 30 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.9, y: 30 }}
            transition={{ duration: 0.3, ease: [0.16, 1, 0.3, 1] }}
            onClick={(e) => e.stopPropagation()}
            className="relative z-10 w-full max-w-4xl glass-panel rounded-2xl overflow-hidden flex flex-col"
          >
            <div className="flex items-center justify-between p-4 border-b border-[#40485d]/15">
              <div>
                <h2 className="text-sm font-headline font-bold text-primary uppercase tracking-wider">
                  {experimentTitle || config.title}
                </h2>
                <p className="text-xs text-on-surface-variant mt-0.5">{config.subtitle}</p>
              </div>
              <button
                onClick={onClose}
                className="p-2 text-on-surface-variant/60 hover:text-on-surface-variant hover:bg-surface-container rounded-lg transition-all"
              >
                <X size={20} />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-4 md:p-6">
              <GraphComp graphData={graphData} />
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}

export default GraphModal
