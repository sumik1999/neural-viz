import React, { useState, useEffect } from 'react'
import TopNav from './components/TopNav'
import SideNav from './components/SideNav'
import HyperparameterPanel from './components/HyperparameterPanel'
import ArchitectureVisualization from './components/ArchitectureVisualization'
import MetricsSection from './components/MetricsSection'
import BackgroundDecor from './components/BackgroundDecor'
import LoginScreen from './components/LoginScreen'
import api, { saveAuth, loadAuth, clearAuth } from './utils/api'
import './index.css'

const VISION_EXPERIMENTS = {
  1: 'Vanilla Transformer',
  2: 'Residual + LayerNorm',
  3: 'Differential Transformer',
  4: 'MTG-inspired Attention',
}

const VISION_DESCRIPTIONS = {
  1: 'Baseline ViT with no residual connections and no LayerNorm.',
  2: 'Pre-LayerNorm transformer with residual connections.',
  3: 'Differential attention with RMSNorm, SwiGLU FFN, and lambda-based attention.',
  4: 'Score-centering and variance-normalized attention with residuals.',
}

const TEXT_EXPERIMENTS = {
  1: 'Vanilla Text Transformer',
  2: 'Residual + LayerNorm Text',
  3: 'Differential Text Transformer',
  4: 'MTG-inspired Text Transformer',
}

const TEXT_DESCRIPTIONS = {
  1: 'Word embeddings + vanilla self-attention for lyric genre classification.',
  2: 'Pre-LN text transformer with residual connections on word sequences.',
  3: 'Differential attention with RMSNorm + SwiGLU for text classification.',
  4: 'MTG score-centering attention on learned word embeddings.',
}

function App() {
  const [user, setUser] = useState(null)
  const [authChecked, setAuthChecked] = useState(false)
  const [loading, setLoading] = useState(false)
  const [activeNav, setActiveNav] = useState('vision')
  const [experiments, setExperiments] = useState({})

  const [visionHyperparams, setVisionHyperparams] = useState({
    dataset: 'CIFAR10',
    n_embd: 128,
    n_head: 4,
    n_layer: 6,
    epochs: 5,
    learning_rate: '3e-4',
  })

  const [textHyperparams, setTextHyperparams] = useState({
    n_embd: 512,
    n_head: 8,
    n_layer: 4,
    epochs: 5,
    learning_rate: '3e-4',
  })

  const isVision = activeNav === 'vision'
  const hyperparams = isVision ? visionHyperparams : textHyperparams
  const setHyperparams = isVision ? setVisionHyperparams : setTextHyperparams

  useEffect(() => {
    const stored = loadAuth()
    if (stored) {
      setUser(stored.user)
    }
    setAuthChecked(true)
  }, [])

  const handleLogin = (data) => {
    const userData = { username: data.username, role: data.role }
    saveAuth(data.access_token, userData)
    setUser(userData)
  }

  const handleLogout = async () => {
    try { await api.post('/auth/logout') } catch {}
    clearAuth()
    setUser(null)
  }

  const waitForCompletion = (sessionId, isText) => {
    const basePath = isText ? '/text/sessions' : '/sessions'
    return new Promise((resolve, reject) => {
      const poll = setInterval(async () => {
        try {
          const res = await api.get(`${basePath}/${sessionId}`)
          if (res.data.status === 'completed') {
            clearInterval(poll)
            const graphRes = await api.get(`${basePath}/${sessionId}/graphs`)
            resolve({ session_id: sessionId, graph_data: graphRes.data.graph_data, final_metrics: graphRes.data.final_metrics })
          } else if (res.data.status === 'failed') {
            clearInterval(poll)
            reject(new Error(`Session ${sessionId} failed`))
          }
        } catch (err) {
          clearInterval(poll)
          reject(err)
        }
      }, 2000)
    })
  }

  const handleTrainingStart = async () => {
    setLoading(true)
    setExperiments({})

    for (let expType = 1; expType <= 4; expType++) {
      if (isVision) {
        const config = {
          dataset: hyperparams.dataset.toLowerCase(),
          n_embd: hyperparams.n_embd,
          n_head: hyperparams.n_head,
          n_layer: hyperparams.n_layer,
          epochs: hyperparams.epochs,
          learning_rate: parseFloat(hyperparams.learning_rate),
          batch_size: 128,
          experiment_type: expType,
        }

        setExperiments((prev) => ({ ...prev, [expType]: { status: 'starting', graph_data: null, final_metrics: null } }))

        try {
          const res = await api.post('/train', config)
          const sessionId = res.data.session_id

          if (res.data.status === 'cached') {
            const graphRes = await api.get(`/sessions/${sessionId}/graphs`)
            setExperiments((prev) => ({ ...prev, [expType]: { status: 'completed', graph_data: graphRes.data.graph_data, final_metrics: graphRes.data.final_metrics } }))
          } else {
            setExperiments((prev) => ({ ...prev, [expType]: { ...prev[expType], status: 'training', session_id: sessionId } }))
            const result = await waitForCompletion(sessionId, false)
            setExperiments((prev) => ({ ...prev, [expType]: { status: 'completed', graph_data: result.graph_data, final_metrics: result.final_metrics } }))
          }
        } catch (err) {
          console.error(`Vision Exp ${expType} failed:`, err)
          setExperiments((prev) => ({ ...prev, [expType]: { ...prev[expType], status: 'failed' } }))
        }
      } else {
        const config = {
          n_embd: hyperparams.n_embd,
          n_head: hyperparams.n_head,
          n_layer: hyperparams.n_layer,
          epochs: hyperparams.epochs,
          learning_rate: parseFloat(hyperparams.learning_rate),
          batch_size: 64,
          experiment_type: expType,
        }

        setExperiments((prev) => ({ ...prev, [expType]: { status: 'starting', graph_data: null, final_metrics: null } }))

        try {
          const res = await api.post('/text/train', config)
          const sessionId = res.data.session_id

          if (res.data.status === 'cached') {
            const graphRes = await api.get(`/text/sessions/${sessionId}/graphs`)
            setExperiments((prev) => ({ ...prev, [expType]: { status: 'completed', graph_data: graphRes.data.graph_data, final_metrics: graphRes.data.final_metrics } }))
          } else {
            setExperiments((prev) => ({ ...prev, [expType]: { ...prev[expType], status: 'training', session_id: sessionId } }))
            const result = await waitForCompletion(sessionId, true)
            setExperiments((prev) => ({ ...prev, [expType]: { status: 'completed', graph_data: result.graph_data, final_metrics: result.final_metrics } }))
          }
        } catch (err) {
          console.error(`Text Exp ${expType} failed:`, err)
          setExperiments((prev) => ({ ...prev, [expType]: { ...prev[expType], status: 'failed' } }))
        }
      }
    }

    setLoading(false)
  }

  if (!authChecked) return null

  if (!user) {
    return (
      <div className="bg-surface-dim selection:bg-primary/30 min-h-screen">
        <LoginScreen onLogin={handleLogin} />
      </div>
    )
  }

  const completedCount = Object.values(experiments).filter((e) => e.status === 'completed').length
  const experimentNames = isVision ? VISION_EXPERIMENTS : TEXT_EXPERIMENTS
  const experimentDescriptions = isVision ? VISION_DESCRIPTIONS : TEXT_DESCRIPTIONS

  return (
    <div className="bg-surface-dim selection:bg-primary/30 min-h-screen">
      <TopNav user={user} onLogout={handleLogout} />
      <SideNav activeNav={activeNav} setActiveNav={setActiveNav} user={user} />
      <main className="md:pl-64 pt-20 pb-12 px-6">
        <header className="mb-10 flex flex-col md:flex-row md:items-end justify-between gap-6">
          <div>
            <h1 className="text-4xl md:text-5xl font-headline font-bold text-on-surface uppercase tracking-tight mb-2">
              {isVision ? (
                <>Vision Transformer <span className="text-primary neon-glow">Training</span></>
              ) : (
                <>Text Transformer <span className="text-primary neon-glow">Training</span></>
              )}
            </h1>
            <p className="text-on-surface-variant font-body max-w-2xl">
              {isVision
                ? 'High-precision attention-based architecture optimization for distributed visual feature synthesis.'
                : 'Lyric genre classification (Rock / Pop / Hip Hop) using self-attention on word embeddings.'
              }
            </p>
            {loading && (
              <div className="mt-3 flex items-center gap-3">
                <div className="w-2 h-2 rounded-full bg-primary animate-pulse" />
                <span className="text-xs text-primary font-mono uppercase tracking-wider">
                  Running experiments {completedCount}/4
                </span>
              </div>
            )}
          </div>
          <button
            onClick={handleTrainingStart}
            disabled={loading}
            className="bg-primary hover:bg-primary-dim text-on-primary px-8 py-4 font-black rounded-lg transition-all hover:shadow-[0_0_25px_rgba(129,236,255,0.3)] active:scale-95 uppercase tracking-widest text-sm disabled:opacity-50"
          >
            {loading ? `TRAINING ${completedCount}/4...` : 'EXECUTE MODEL TRAINING'}
          </button>
        </header>

        <div className="grid grid-cols-12 gap-6">
          <HyperparameterPanel
            hyperparams={hyperparams}
            setHyperparams={setHyperparams}
            loading={loading}
            isVision={isVision}
          />
          <ArchitectureVisualization hyperparams={hyperparams} />
          <MetricsSection
            experiments={experiments}
            loading={loading}
            experimentNames={experimentNames}
            experimentDescriptions={experimentDescriptions}
          />
        </div>
      </main>
      <BackgroundDecor />
    </div>
  )
}

export default App
