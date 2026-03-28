import React, { useState, useEffect } from 'react'
import axios from 'axios'
import TrainingPanel from './components/TrainingPanel'
import NetworkVisualization from './components/NetworkVisualization'
import WeightHeatmap from './components/WeightHeatmap'
import './App.css'

const API_BASE = 'http://localhost:8000/api'

function App() {
  const [sessions, setSessions] = useState([])
  const [selectedSession, setSelectedSession] = useState(null)
  const [weights, setWeights] = useState(null)
  const [loading, setLoading] = useState(false)
  const [selectedLayer, setSelectedLayer] = useState(0)

  useEffect(() => {
    fetchSessions()
  }, [])

  const fetchSessions = async () => {
    try {
      const res = await axios.get(`${API_BASE}/sessions`)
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
      const res = await axios.get(`${API_BASE}/weights/${sessionId}`)
      setWeights(res.data.weights)
    } catch (err) {
      console.error('Failed to fetch weights:', err)
    } finally {
      setLoading(false)
    }
  }

  const handleTrainingStart = async (config) => {
    setLoading(true)
    try {
      const res = await axios.post(`${API_BASE}/train`, config)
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
        const res = await axios.get(`${API_BASE}/sessions/${sessionId}`)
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

  return (
    <div className="app">
      <header className="app-header">
        <h1>Neural Network Visualization</h1>
        <p>Attention-based CNN with {selectedSession?.num_layers || 0} layers</p>
      </header>
      
      <div className="app-content">
        <aside className="sidebar">
          <TrainingPanel 
            onTrain={handleTrainingStart} 
            loading={loading}
            sessions={sessions}
            selectedSession={selectedSession}
            onSelectSession={selectSession}
          />
        </aside>
        
        <main className="main-content">
          {loading && !weights && (
            <div className="loading-overlay">
              <div className="spinner"></div>
              <p>Processing...</p>
            </div>
          )}
          
          {weights && (
            <>
              <div className="layer-selector">
                <label>Select Layer: </label>
                <select 
                  value={selectedLayer} 
                  onChange={(e) => setSelectedLayer(Number(e.target.value))}
                >
                  {Array.from({ length: (selectedSession?.num_layers || 3) + 1 }, (_, i) => (
                    <option key={i} value={i}>
                      {i === 0 ? 'Input/CNN Layers' : `Attention Block ${i}`}
                    </option>
                  ))}
                </select>
              </div>
              
              <NetworkVisualization 
                weights={weights} 
                numLayers={selectedSession?.num_layers || 3}
                selectedLayer={selectedLayer}
              />
              
              <WeightHeatmap 
                weights={weights} 
                layerIndex={selectedLayer}
                numLayers={selectedSession?.num_layers || 3}
              />
            </>
          )}
          
          {!weights && !loading && (
            <div className="placeholder">
              <p>Start training to visualize neural network weights</p>
            </div>
          )}
        </main>
      </div>
    </div>
  )
}

export default App
