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

function App() {
  const [user, setUser] = useState(null)
  const [authChecked, setAuthChecked] = useState(false)
  const [sessions, setSessions] = useState([])
  const [selectedSession, setSelectedSession] = useState(null)
  const [weights, setWeights] = useState(null)
  const [loading, setLoading] = useState(false)
  const [hyperparams, setHyperparams] = useState({
    dataset: 'CIFAR10',
    n_embd: 128,
    n_head: 4,
    n_layer: 6,
    epochs: 5,
    learning_rate: '3e-4',
  })
  const [activeNav, setActiveNav] = useState('vision')
  const [metrics, setMetrics] = useState({
    trainingLoss: 0.0421,
    top1Accuracy: 92.4,
    lrDecay: '1.2e-5',
    valError: 4.18,
  })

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
    try {
      await api.post('/auth/logout')
    } catch {}
    clearAuth()
    setUser(null)
  }

  useEffect(() => {
    if (user) {
      fetchSessions()
    }
  }, [user])

  const fetchSessions = async () => {
    try {
      const res = await api.get('/sessions')
      setSessions(res.data.sessions || [])
      if (res.data.sessions?.length > 0 && !selectedSession) {
        const latest = res.data.sessions[0]
        if (latest.status === 'completed') {
          selectSession(latest)
        }
      }
    } catch (err) {
      console.error('Failed to fetch sessions:', err)
    }
  }

  const selectSession = async (session) => {
    setSelectedSession(session)
    if (session.status === 'completed') {
      await fetchWeights(session.id)
    }
  }

  const fetchWeights = async (sessionId) => {
    setLoading(true)
    try {
      const res = await api.get(`/weights/${sessionId}`)
      setWeights(res.data.weights)
    } catch (err) {
      console.error('Failed to fetch weights:', err)
    } finally {
      setLoading(false)
    }
  }

  const handleTrainingStart = async () => {
    setLoading(true)
    const config = {
      dataset: hyperparams.dataset.toLowerCase(),
      num_layers: hyperparams.n_layer,
      epochs: hyperparams.epochs,
      batch_size: 32,
      learning_rate: parseFloat(hyperparams.learning_rate),
    }
    try {
      const res = await api.post('/train', config)
      setSelectedSession({ id: res.data.session_id, status: 'training', ...config })
      pollForCompletion(res.data.session_id)
    } catch (err) {
      console.error('Training failed:', err)
      setLoading(false)
    }
  }

  const pollForCompletion = async (sessionId) => {
    const poll = setInterval(async () => {
      try {
        const res = await api.get(`/sessions/${sessionId}`)
        if (res.data.status === 'completed') {
          clearInterval(poll)
          await fetchWeights(sessionId)
          await fetchSessions()
        } else if (res.data.status === 'failed') {
          clearInterval(poll)
          setLoading(false)
        }
      } catch (err) {
        console.error('Polling error:', err)
      }
    }, 2000)
  }

  if (!authChecked) return null

  if (!user) {
    return (
      <div className="bg-surface-dim selection:bg-primary/30 min-h-screen">
        <LoginScreen onLogin={handleLogin} />
      </div>
    )
  }

  return (
    <div className="bg-surface-dim selection:bg-primary/30 min-h-screen">
      <TopNav user={user} onLogout={handleLogout} />
      <SideNav activeNav={activeNav} setActiveNav={setActiveNav} user={user} />
      <main className="md:pl-64 pt-20 pb-12 px-6">
        <header className="mb-10 flex flex-col md:flex-row md:items-end justify-between gap-6">
          <div>
            <h1 className="text-4xl md:text-5xl font-headline font-bold text-on-surface uppercase tracking-tight mb-2">
              Vision Transformer <span className="text-primary neon-glow">Training</span>
            </h1>
            <p className="text-on-surface-variant font-body max-w-2xl">
              High-precision attention-based architecture optimization for distributed visual feature synthesis.
            </p>
          </div>
          <button
            onClick={handleTrainingStart}
            disabled={loading}
            className="bg-primary hover:bg-primary-dim text-on-primary px-8 py-4 font-black rounded-lg transition-all hover:shadow-[0_0_25px_rgba(129,236,255,0.3)] active:scale-95 uppercase tracking-widest text-sm disabled:opacity-50"
          >
            {loading ? 'TRAINING...' : 'EXECUTE MODEL TRAINING'}
          </button>
        </header>

        <div className="grid grid-cols-12 gap-6">
          <HyperparameterPanel
            hyperparams={hyperparams}
            setHyperparams={setHyperparams}
            loading={loading}
          />
          <ArchitectureVisualization hyperparams={hyperparams} />
          <MetricsSection />
        </div>
      </main>
      <BackgroundDecor />
    </div>
  )
}

export default App
