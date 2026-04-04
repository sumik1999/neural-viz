import React from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { X, ExternalLink } from 'lucide-react'

const COLAB_LINK = 'https://colab.research.google.com/drive/1uVhS1La3RT6Nf81_0b6mzeLw2V76GGmL#scrollTo=RIyRQQP5pJRy'
const COLAB_NOTEBOOK_ID = '1uVhS1La3RT6Nf81_0b6mzeLw2V76GGmL'
const COLAB_PROXY = `/api/colab-notebook/${COLAB_NOTEBOOK_ID}`

function EnlargedTrainingLoss({ value }) {
  const barHeights = [80, 70, 65, 50, 45, 30, 25, 20]
  return (
    <div className="glass-panel p-6 rounded-xl h-full">
      <div className="flex justify-between items-start mb-6">
        <span className="text-xs uppercase font-bold text-outline tracking-widest">Training Loss</span>
        <span className="text-sm text-primary font-mono">{value}</span>
      </div>
      <div className="h-64 flex items-end gap-2">
        {barHeights.map((h, i) => (
          <motion.div
            key={i}
            initial={{ height: 0 }}
            animate={{ height: `${h}%` }}
            transition={{ duration: 0.6, delay: 0.1 + i * 0.05, ease: 'easeOut' }}
            whileHover={{ backgroundColor: 'rgb(129, 236, 255)' }}
            className="bg-primary/20 transition-colors flex-1 rounded-t-sm"
          />
        ))}
      </div>
    </div>
  )
}

function EnlargedTop1Accuracy({ value }) {
  const points = [
    [0, 40], [10, 35], [20, 38], [30, 30], [40, 25],
    [50, 28], [60, 18], [70, 15], [80, 12], [90, 10], [100, 8],
  ]
  const pathD = points.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x},${y}`).join(' ')
  const areaD = `${pathD} L100,40 L0,40 Z`

  return (
    <div className="glass-panel p-6 rounded-xl h-full">
      <div className="flex justify-between items-start mb-6">
        <span className="text-xs uppercase font-bold text-outline tracking-widest">Top-1 Accuracy</span>
        <span className="text-sm text-tertiary font-mono">{value}%</span>
      </div>
      <div className="h-64 relative overflow-hidden">
        <svg className="w-full h-full stroke-tertiary fill-tertiary/5 stroke-2" viewBox="0 0 100 40">
          <motion.path
            d={areaD}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 1, delay: 0.2 }}
          />
          <motion.path
            d={pathD}
            fill="none"
            initial={{ pathLength: 0 }}
            animate={{ pathLength: 1 }}
            transition={{ duration: 1.5, delay: 0.2, ease: 'easeOut' }}
          />
        </svg>
      </div>
    </div>
  )
}

function EnlargedLRDecay({ value }) {
  return (
    <div className="glass-panel p-6 rounded-xl h-full">
      <div className="flex justify-between items-start mb-6">
        <span className="text-xs uppercase font-bold text-outline tracking-widest">LR Decay</span>
        <span className="text-sm text-secondary font-mono">{value}</span>
      </div>
      <div className="h-64 flex items-center justify-center">
        <div className="w-full h-2 bg-surface-container rounded-full relative">
          <motion.div
            initial={{ width: 0 }}
            animate={{ width: '75%' }}
            transition={{ duration: 1.2, delay: 0.2, ease: 'easeOut' }}
            className="absolute left-0 top-0 h-full bg-secondary rounded-full"
          />
          <motion.div
            initial={{ left: 0, opacity: 0 }}
            animate={{ left: '75%', opacity: 1 }}
            transition={{ duration: 1.2, delay: 0.2, ease: 'easeOut' }}
            className="absolute -top-2 w-6 h-6 rounded-full bg-secondary shadow-[0_0_15px_#a68cff]"
          />
        </div>
      </div>
    </div>
  )
}

function EnlargedValError({ value }) {
  const bars = [60, 55, 48, 42]
  return (
    <div className="glass-panel p-6 rounded-xl h-full">
      <div className="flex justify-between items-start mb-6">
        <span className="text-xs uppercase font-bold text-outline tracking-widest">Val Error</span>
        <span className="text-sm text-error font-mono">{value}%</span>
      </div>
      <div className="h-64 grid grid-cols-4 items-end gap-3">
        {bars.map((h, i) => (
          <motion.div
            key={i}
            initial={{ height: 0 }}
            animate={{ height: `${h}%` }}
            transition={{ duration: 0.5, delay: 0.2 + i * 0.1, ease: 'easeOut' }}
            className="bg-error/10 border-t-2 border-error rounded-t-sm"
          />
        ))}
      </div>
    </div>
  )
}

const enlargedComponents = {
  trainingLoss: EnlargedTrainingLoss,
  top1Accuracy: EnlargedTop1Accuracy,
  lrDecay: EnlargedLRDecay,
  valError: EnlargedValError,
}

function GraphModal({ isOpen, onClose, graphType, graphValue, experimentTitle }) {
  const EnlargedGraph = enlargedComponents[graphType]

  if (!EnlargedGraph) return null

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
            className="relative z-10 w-full max-w-6xl max-h-[90vh] glass-panel rounded-2xl overflow-hidden flex flex-col"
          >
            <div className="flex items-center justify-between p-4 border-b border-[#40485d]/15">
              <div>
                <h2 className="text-sm font-headline font-bold text-primary uppercase tracking-wider">
                  {experimentTitle}
                </h2>
                <p className="text-xs text-on-surface-variant mt-0.5">
                  {graphType === 'trainingLoss' && 'Training Loss Analysis'}
                  {graphType === 'top1Accuracy' && 'Top-1 Accuracy Analysis'}
                  {graphType === 'lrDecay' && 'Learning Rate Decay Analysis'}
                  {graphType === 'valError' && 'Validation Error Analysis'}
                </p>
              </div>
              <button
                onClick={onClose}
                className="p-2 text-on-surface-variant/60 hover:text-on-surface-variant hover:bg-surface-container rounded-lg transition-all"
              >
                <X size={20} />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-4 md:p-6">
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <div>
                  <h3 className="text-[10px] uppercase font-bold text-outline tracking-widest mb-3">
                    Enlarged View
                  </h3>
                  <EnlargedGraph value={graphValue} />
                </div>

                <div className="flex flex-col min-h-0">
                  <div className="flex items-center justify-between mb-3">
                    <h3 className="text-[10px] uppercase font-bold text-outline tracking-widest">
                      Google Colab Notebook
                    </h3>
                    <a
                      href={COLAB_LINK}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="flex items-center gap-1.5 text-xs text-primary hover:text-primary-dim transition-colors"
                    >
                      <ExternalLink size={12} />
                      Open in Colab
                    </a>
                  </div>

                  <div className="glass-panel rounded-xl overflow-hidden flex-1 min-h-[400px] lg:min-h-0 relative bg-white">
                    <iframe
                      src={COLAB_PROXY}
                      className="w-full h-full min-h-[400px] lg:min-h-[500px] border-0"
                      title="Google Colab Notebook"
                      sandbox="allow-scripts allow-same-origin allow-popups allow-forms allow-popups-to-escape-sandbox"
                    />

                    <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#091328]/95 backdrop-blur-sm gap-4 p-6 opacity-0 hover:opacity-100 pointer-events-none transition-opacity">
                      <div className="w-16 h-16 rounded-2xl bg-[#f9ab00]/10 flex items-center justify-center mb-2">
                        <svg viewBox="0 0 24 24" className="w-8 h-8" fill="#f9ab00">
                          <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-1 17.93c-3.95-.49-7-3.85-7-7.93 0-.62.08-1.21.21-1.79L9 15v1c0 1.1.9 2 2 2v1.93zm6.9-2.54c-.26-.81-1-1.39-1.9-1.39h-1v-3c0-.55-.45-1-1-1H8v-2h2c.55 0 1-.45 1-1V7h2c1.1 0 2-.9 2-2v-.41c2.93 1.19 5 4.06 5 7.41 0 2.08-.8 3.97-2.1 5.39z"/>
                        </svg>
                      </div>
                      <p className="text-on-surface text-sm font-medium text-center">
                        Google Colab Notebook
                      </p>
                      <p className="text-on-surface-variant text-xs text-center max-w-sm pointer-events-auto">
                        Hover to see this overlay. Click below to open the notebook directly.
                      </p>
                      <a
                        href={COLAB_LINK}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="flex items-center gap-2 bg-[#f9ab00] hover:bg-[#f9a000] text-black px-5 py-2.5 rounded-lg font-bold text-sm uppercase tracking-wide transition-all hover:shadow-[0_0_20px_rgba(249,171,0,0.3)] pointer-events-auto"
                      >
                        <ExternalLink size={16} />
                        Open in Google Colab
                      </a>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}

export default GraphModal
