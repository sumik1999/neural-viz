import React, { useState } from 'react'
import { motion } from 'framer-motion'
import { Maximize2 } from 'lucide-react'
import GraphModal from './GraphModal'

function MiniLineSVG({ datasets, colors, dashes }) {
  const allVals = datasets.flat()
  if (allVals.length === 0) return <div className="h-24 flex items-center justify-center text-on-surface-variant text-xs">No data</div>
  const maxVal = Math.max(...allVals, 1)

  return (
    <div className="h-24 relative">
      <svg className="w-full h-full" viewBox="0 0 100 100" preserveAspectRatio="none">
        {datasets.map((vals, di) =>
          vals && vals.length > 1 ? (
            <polyline
              key={di}
              fill="none"
              stroke={colors[di % colors.length]}
              strokeWidth="1.5"
              strokeDasharray={dashes?.[di] ? '4,2' : 'none'}
              points={vals.map((v, i) => `${(i / (vals.length - 1)) * 100},${100 - (v / maxVal) * 90}`).join(' ')}
            />
          ) : null
        )}
      </svg>
    </div>
  )
}

function ErrorGraphCard({ data, onClick }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4 }}
      whileHover={data ? { y: -4, boxShadow: '0 0 20px rgba(129,236,255,0.1)' } : {}}
      onClick={data ? onClick : undefined}
      className={`glass-panel p-5 rounded-xl relative group ${data ? 'cursor-pointer' : ''}`}
    >
      {data && (
        <div className="absolute top-3 right-3 opacity-0 group-hover:opacity-100 transition-opacity">
          <Maximize2 size={14} className="text-primary/40" />
        </div>
      )}
      <span className="text-[10px] uppercase font-bold text-outline tracking-widest">Error (Train/Val/Test)</span>
      {data ? (
        <MiniLineSVG datasets={[data.train_errors, data.val_errors, data.test_errors]} colors={['#81ecff', '#aaffdc', '#ff716c']} dashes={[false, false, true]} />
      ) : (
        <div className="h-24 flex items-center justify-center text-on-surface-variant text-xs">Waiting...</div>
      )}
    </motion.div>
  )
}

function AccuracyGraphCard({ data, onClick }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: 0.05 }}
      whileHover={data ? { y: -4, boxShadow: '0 0 20px rgba(170,255,220,0.1)' } : {}}
      onClick={data ? onClick : undefined}
      className={`glass-panel p-5 rounded-xl relative group ${data ? 'cursor-pointer' : ''}`}
    >
      {data && (
        <div className="absolute top-3 right-3 opacity-0 group-hover:opacity-100 transition-opacity">
          <Maximize2 size={14} className="text-tertiary/40" />
        </div>
      )}
      <span className="text-[10px] uppercase font-bold text-outline tracking-widest">Accuracy (Train/Val/Test)</span>
      {data ? (
        <MiniLineSVG datasets={[data.train_accuracies, data.val_accuracies, data.test_accuracies]} colors={['#81ecff', '#aaffdc', '#ff716c']} dashes={[false, false, true]} />
      ) : (
        <div className="h-24 flex items-center justify-center text-on-surface-variant text-xs">Waiting...</div>
      )}
    </motion.div>
  )
}

function StableRankLayerCard({ data, onClick }) {
  if (!data) {
    return (
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.4, delay: 0.1 }} className="glass-panel p-5 rounded-xl">
        <span className="text-[10px] uppercase font-bold text-outline tracking-widest">Stable Rank / Layer</span>
        <div className="h-24 flex items-center justify-center text-on-surface-variant text-xs">Waiting...</div>
      </motion.div>
    )
  }

  const layerKeys = Object.keys(data.layers)
  const allVals = layerKeys.flatMap((k) => data.layers[k])
  const maxVal = Math.max(...allVals, 1)
  const colors = ['#81ecff', '#aaffdc', '#a68cff', '#ff716c', '#f9ab00', '#ff6fb5']

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: 0.1 }}
      whileHover={{ y: -4, boxShadow: '0 0 20px rgba(166,140,255,0.1)' }}
      onClick={onClick}
      className="glass-panel p-5 rounded-xl cursor-pointer group relative"
    >
      <div className="absolute top-3 right-3 opacity-0 group-hover:opacity-100 transition-opacity">
        <Maximize2 size={14} className="text-secondary/40" />
      </div>
      <span className="text-[10px] uppercase font-bold text-outline tracking-widest">Stable Rank / Layer</span>
      <div className="h-24 relative">
        <svg className="w-full h-full" viewBox="0 0 100 100" preserveAspectRatio="none">
          {layerKeys.map((key, li) => {
            const vals = data.layers[key]
            if (!vals || vals.length < 2) return null
            return (
              <polyline
                key={key}
                fill="none"
                stroke={colors[li % colors.length]}
                strokeWidth="1"
                points={vals.map((v, i) => `${(i / (vals.length - 1)) * 100},${100 - (v / maxVal) * 90}`).join(' ')}
              />
            )
          })}
        </svg>
      </div>
    </motion.div>
  )
}

function StableRankEpochsCard({ data, onClick }) {
  if (!data) {
    return (
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.4, delay: 0.15 }} className="glass-panel p-5 rounded-xl">
        <span className="text-[10px] uppercase font-bold text-outline tracking-widest">Stable Rank / Steps</span>
        <div className="h-24 flex items-center justify-center text-on-surface-variant text-xs">Waiting...</div>
      </motion.div>
    )
  }

  const maxVal = Math.max(...data.values, 1)

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: 0.15 }}
      whileHover={{ y: -4, boxShadow: '0 0 20px rgba(255,113,108,0.1)' }}
      onClick={onClick}
      className="glass-panel p-5 rounded-xl cursor-pointer group relative"
    >
      <div className="absolute top-3 right-3 opacity-0 group-hover:opacity-100 transition-opacity">
        <Maximize2 size={14} className="text-error/40" />
      </div>
      <span className="text-[10px] uppercase font-bold text-outline tracking-widest">Stable Rank / Steps</span>
      <div className="h-24 relative">
        <svg className="w-full h-full" viewBox="0 0 100 100" preserveAspectRatio="none">
          {data.values.length > 1 && (
            <polyline
              fill="none"
              stroke="#a68cff"
              strokeWidth="1.5"
              points={data.values.map((v, i) => `${(i / (data.values.length - 1)) * 100},${100 - (v / maxVal) * 90}`).join(' ')}
            />
          )}
        </svg>
      </div>
    </motion.div>
  )
}

const STATUS_BADGE = {
  starting: { text: 'QUEUED', cls: 'bg-secondary/20 text-secondary' },
  training: { text: 'TRAINING', cls: 'bg-primary/20 text-primary animate-pulse' },
  completed: { text: 'COMPLETED', cls: 'bg-tertiary/20 text-tertiary' },
  failed: { text: 'FAILED', cls: 'bg-error/20 text-error' },
}

function ExperimentBlock({ index, experiment, experimentName, experimentDescription }) {
  const [modal, setModal] = useState({ open: false, type: null })
  const openModal = (type) => setModal({ open: true, type })
  const closeModal = () => setModal({ open: false, type: null })

  const status = experiment?.status
  const graphData = experiment?.graph_data
  const metrics = experiment?.final_metrics
  const badge = STATUS_BADGE[status] || STATUS_BADGE.starting

  return (
    <motion.div
      initial={{ opacity: 0, y: 30 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, delay: index * 0.1 }}
      className="col-span-12"
    >
      <div className="mb-4 flex items-center gap-4">
        <h2 className="text-xl font-headline font-bold text-primary uppercase tracking-wider">
          Experiment {index + 1}: {experimentName}
        </h2>
        <span className={`text-[10px] font-bold px-2.5 py-1 rounded-full uppercase tracking-widest ${badge.cls}`}>
          {badge.text}
        </span>
        <p className="text-sm text-on-surface-variant font-body">{experimentDescription}</p>
      </div>

      <section className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-6 mb-4">
        <ErrorGraphCard data={graphData?.error_graph || null} onClick={() => openModal('error')} />
        <AccuracyGraphCard data={graphData?.accuracy_graph || null} onClick={() => openModal('accuracy')} />
        <StableRankLayerCard data={graphData?.stable_rank_per_layer || null} onClick={() => openModal('sr_layer')} />
        <StableRankEpochsCard data={graphData?.stable_rank_over_epochs || null} onClick={() => openModal('sr_epochs')} />
      </section>

      {metrics && (
        <div className="glass-panel p-4 rounded-xl mb-2">
          <div className="grid grid-cols-3 gap-4 text-sm">
            <div>
              <span className="text-on-surface-variant">Train: </span>
              <span className="text-primary font-mono">{metrics.train_error?.toFixed(1)}% err</span>
              <span className="text-on-surface-variant mx-1">/</span>
              <span className="text-primary font-mono">{metrics.train_accuracy?.toFixed(1)}% acc</span>
            </div>
            <div>
              <span className="text-on-surface-variant">Val: </span>
              <span className="text-tertiary font-mono">{metrics.val_error?.toFixed(1)}% err</span>
              <span className="text-on-surface-variant mx-1">/</span>
              <span className="text-tertiary font-mono">{metrics.val_accuracy?.toFixed(1)}% acc</span>
            </div>
            <div>
              <span className="text-on-surface-variant">Test: </span>
              <span className="text-error font-mono">{metrics.test_error?.toFixed(1)}% err</span>
              <span className="text-on-surface-variant mx-1">/</span>
              <span className="text-error font-mono">{metrics.test_accuracy?.toFixed(1)}% acc</span>
            </div>
          </div>
        </div>
      )}

      <GraphModal
        isOpen={modal.open}
        onClose={closeModal}
        graphType={modal.type}
        graphData={graphData}
        experimentTitle={`Experiment ${index + 1}: ${experimentName}`}
      />
    </motion.div>
  )
}

function MetricsSection({ experiments, loading, experimentNames, experimentDescriptions }) {
  const hasAny = Object.keys(experiments).length > 0

  if (!hasAny && !loading) {
    return (
      <div className="col-span-12">
        <div className="glass-panel p-8 rounded-xl text-center">
          <p className="text-on-surface-variant text-sm">Click "Execute Model Training" to run all 4 experiments.</p>
        </div>
      </div>
    )
  }

  return (
    <div className="col-span-12 space-y-8">
      {[1, 2, 3, 4].map((expType) => (
        <ExperimentBlock
          key={expType}
          index={expType - 1}
          experiment={experiments[expType] || { status: 'starting' }}
          experimentName={experimentNames[expType]}
          experimentDescription={experimentDescriptions[expType]}
        />
      ))}
    </div>
  )
}

export default MetricsSection
