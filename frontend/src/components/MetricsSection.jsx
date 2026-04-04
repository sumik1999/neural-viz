import React, { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Maximize2 } from 'lucide-react'
import GraphModal from './GraphModal'

function TrainingLossCard({ value, onClick }) {
  const barHeights = [80, 70, 65, 50, 45, 30, 25, 20]

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: 0.5 }}
      whileHover={{ y: -4, boxShadow: '0 0 20px rgba(129,236,255,0.1)' }}
      onClick={onClick}
      className="glass-panel p-5 rounded-xl cursor-pointer group relative"
    >
      <div className="absolute top-3 right-3 opacity-0 group-hover:opacity-100 transition-opacity">
        <Maximize2 size={14} className="text-primary/40" />
      </div>
      <div className="flex justify-between items-start mb-4">
        <span className="text-[10px] uppercase font-bold text-outline tracking-widest">Training Loss</span>
        <span className="text-xs text-primary font-mono">{value}</span>
      </div>
      <div className="h-24 flex items-end gap-1">
        {barHeights.map((h, i) => (
          <motion.div
            key={i}
            initial={{ height: 0 }}
            animate={{ height: `${h}%` }}
            transition={{ duration: 0.6, delay: 0.7 + i * 0.05, ease: 'easeOut' }}
            whileHover={{ backgroundColor: 'rgb(129, 236, 255)' }}
            className="bg-primary/20 transition-colors flex-1 rounded-t-sm"
          />
        ))}
      </div>
    </motion.div>
  )
}

function Top1AccuracyCard({ value, onClick }) {
  const points = [
    [0, 40], [10, 35], [20, 38], [30, 30], [40, 25],
    [50, 28], [60, 18], [70, 15], [80, 12], [90, 10], [100, 8],
  ]

  const pathD = points.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x},${y}`).join(' ')
  const areaD = `${pathD} L100,40 L0,40 Z`

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: 0.6 }}
      whileHover={{ y: -4, boxShadow: '0 0 20px rgba(170,255,220,0.1)' }}
      onClick={onClick}
      className="glass-panel p-5 rounded-xl cursor-pointer group relative"
    >
      <div className="absolute top-3 right-3 opacity-0 group-hover:opacity-100 transition-opacity">
        <Maximize2 size={14} className="text-tertiary/40" />
      </div>
      <div className="flex justify-between items-start mb-4">
        <span className="text-[10px] uppercase font-bold text-outline tracking-widest">Top-1 Accuracy</span>
        <span className="text-xs text-tertiary font-mono">{value}%</span>
      </div>
      <div className="h-24 relative overflow-hidden">
        <svg className="w-full h-full stroke-tertiary fill-tertiary/5 stroke-2" viewBox="0 0 100 40">
          <motion.path
            d={areaD}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 1, delay: 0.8 }}
          />
          <motion.path
            d={pathD}
            fill="none"
            initial={{ pathLength: 0 }}
            animate={{ pathLength: 1 }}
            transition={{ duration: 1.5, delay: 0.8, ease: 'easeOut' }}
          />
        </svg>
      </div>
    </motion.div>
  )
}

function LRDecayCard({ value, onClick }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: 0.7 }}
      whileHover={{ y: -4, boxShadow: '0 0 20px rgba(166,140,255,0.1)' }}
      onClick={onClick}
      className="glass-panel p-5 rounded-xl cursor-pointer group relative"
    >
      <div className="absolute top-3 right-3 opacity-0 group-hover:opacity-100 transition-opacity">
        <Maximize2 size={14} className="text-secondary/40" />
      </div>
      <div className="flex justify-between items-start mb-4">
        <span className="text-[10px] uppercase font-bold text-outline tracking-widest">LR Decay</span>
        <span className="text-xs text-secondary font-mono">{value}</span>
      </div>
      <div className="h-24 flex items-center justify-center">
        <div className="w-full h-1 bg-surface-container rounded-full relative">
          <motion.div
            initial={{ width: 0 }}
            animate={{ width: '75%' }}
            transition={{ duration: 1.2, delay: 0.9, ease: 'easeOut' }}
            className="absolute left-0 top-0 h-full bg-secondary"
          />
          <motion.div
            initial={{ left: 0, opacity: 0 }}
            animate={{ left: '75%', opacity: 1 }}
            transition={{ duration: 1.2, delay: 0.9, ease: 'easeOut' }}
            className="absolute -top-1 w-3 h-3 rounded-full bg-secondary shadow-[0_0_10px_#a68cff]"
          />
        </div>
      </div>
    </motion.div>
  )
}

function ValErrorCard({ value, onClick }) {
  const bars = [60, 55, 48, 42]

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: 0.8 }}
      whileHover={{ y: -4, boxShadow: '0 0 20px rgba(255,113,108,0.1)' }}
      onClick={onClick}
      className="glass-panel p-5 rounded-xl cursor-pointer group relative"
    >
      <div className="absolute top-3 right-3 opacity-0 group-hover:opacity-100 transition-opacity">
        <Maximize2 size={14} className="text-error/40" />
      </div>
      <div className="flex justify-between items-start mb-4">
        <span className="text-[10px] uppercase font-bold text-outline tracking-widest">Val Error</span>
        <span className="text-xs text-error font-mono">{value}%</span>
      </div>
      <div className="h-24 grid grid-cols-4 items-end gap-2">
        {bars.map((h, i) => (
          <motion.div
            key={i}
            initial={{ height: 0 }}
            animate={{ height: `${h}%` }}
            transition={{ duration: 0.5, delay: 1.0 + i * 0.1, ease: 'easeOut' }}
            className="bg-error/10 border-t border-error"
          />
        ))}
      </div>
    </motion.div>
  )
}

const experiments = [
  {
    title: 'Experiment 1',
    description: 'Baseline model with default hyperparameters and standard learning rate schedule.',
    metrics: { trainingLoss: 0.0421, top1Accuracy: 92.4, lrDecay: '1.2e-5', valError: 4.18 },
    summary: 'Baseline performance established. The model converges steadily with standard hyperparameters. Training loss decreases monotonically and top-1 accuracy reaches 92.4%. Validation error remains moderate, suggesting room for improvement through hyperparameter tuning.',
  },
  {
    title: 'Experiment 2',
    description: 'Increased learning rate with cosine annealing schedule and augmented dataset.',
    metrics: { trainingLoss: 0.0312, top1Accuracy: 94.1, lrDecay: '3.5e-5', valError: 3.62 },
    summary: 'Higher learning rate with cosine annealing yielded faster convergence and improved accuracy. Data augmentation helped reduce overfitting, bringing validation error down to 3.62%. The learning rate decay trajectory shows a smoother descent curve compared to the baseline.',
  },
  {
    title: 'Experiment 3',
    description: 'Increased model depth (8 layers) with dropout regularization and warmup scheduling.',
    metrics: { trainingLoss: 0.0278, top1Accuracy: 95.3, lrDecay: '8.0e-6', valError: 2.95 },
    summary: 'Deeper architecture with dropout regularization significantly improved generalization. Top-1 accuracy exceeded 95% with a notable reduction in validation error. The warmup schedule prevented early instability, though training time increased by approximately 40%. LR decay reached a lower minimum, indicating better fine-tuning in later epochs.',
  },
  {
    title: 'Experiment 4',
    description: 'Optimal configuration: depth 8, cosine annealing, augmentation, dropout, and label smoothing.',
    metrics: { trainingLoss: 0.0195, top1Accuracy: 96.8, lrDecay: '4.2e-6', valError: 1.87 },
    summary: 'Combining all optimizations produced the best results. Label smoothing alongside dropout further reduced the generalization gap. Training loss reached 0.0195 and top-1 accuracy approached 97%. Validation error dropped below 2%, confirming that the combined strategy effectively addresses overfitting while maintaining strong training dynamics.',
  },
]

const graphTypes = ['trainingLoss', 'top1Accuracy', 'lrDecay', 'valError']
const metricKeys = ['trainingLoss', 'top1Accuracy', 'lrDecay', 'valError']

function ExperimentBlock({ title, description, metrics, summary, index }) {
  const [modal, setModal] = useState({ open: false, type: null, value: null })

  const openModal = (type, value) => setModal({ open: true, type, value })
  const closeModal = () => setModal({ open: false, type: null, value: null })

  const cards = [
    <TrainingLossCard value={metrics.trainingLoss} onClick={() => openModal('trainingLoss', metrics.trainingLoss)} />,
    <Top1AccuracyCard value={metrics.top1Accuracy} onClick={() => openModal('top1Accuracy', metrics.top1Accuracy)} />,
    <LRDecayCard value={metrics.lrDecay} onClick={() => openModal('lrDecay', metrics.lrDecay)} />,
    <ValErrorCard value={metrics.valError} onClick={() => openModal('valError', metrics.valError)} />,
  ]

  return (
    <motion.div
      initial={{ opacity: 0, y: 30 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, delay: 0.3 + index * 0.15 }}
      className="col-span-12"
    >
      <div className="mb-4 flex items-baseline gap-4">
        <h2 className="text-xl font-headline font-bold text-primary uppercase tracking-wider">
          {title}
        </h2>
        <p className="text-sm text-on-surface-variant font-body">{description}</p>
      </div>

      <section className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-6 mb-5">
        {cards}
      </section>

      <div className="glass-panel p-4 rounded-xl mb-2">
        <h3 className="text-[10px] uppercase font-bold text-outline tracking-widest mb-2">
          Summary
        </h3>
        <p className="text-sm text-on-surface-variant font-body leading-relaxed">{summary}</p>
      </div>

      <GraphModal
        isOpen={modal.open}
        onClose={closeModal}
        graphType={modal.type}
        graphValue={modal.value}
        experimentTitle={title}
      />
    </motion.div>
  )
}

function MetricsSection() {
  return (
    <div className="col-span-12 space-y-8">
      {experiments.map((exp, i) => (
        <ExperimentBlock key={i} {...exp} index={i} />
      ))}
    </div>
  )
}

export default MetricsSection
