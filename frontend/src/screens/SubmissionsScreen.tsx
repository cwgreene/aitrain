import React, { useState, useEffect } from 'react';
import './SubmissionsScreen.css';

interface Submission {
  id: number;
  submission_date: string;
  label: number;
  created_at: string;
  image_base64: string;
}

interface SubmissionsResponse {
  submissions: Submission[];
  total: number;
}

const SubmissionsScreen: React.FC = () => {
  const [submissions, setSubmissions] = useState<Submission[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchSubmissions();
  }, []);

  const fetchSubmissions = async () => {
    try {
      setLoading(true);
      const response = await fetch('api/submissions');
      
      if (!response.ok) {
        throw new Error('Failed to fetch submissions');
      }
      
      const data: SubmissionsResponse = await response.json();
      setSubmissions(data.submissions);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An error occurred');
    } finally {
      setLoading(false);
    }
  };

  const formatDate = (dateString: string) => {
    return new Date(dateString).toLocaleDateString('en-US', {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit'
    });
  };

  if (loading) {
    return (
      <main className="App-main">
        <div className="submissions-container">
          <h2>Submissions</h2>
          <p>Loading submissions...</p>
        </div>
      </main>
    );
  }

  if (error) {
    return (
      <main className="App-main">
        <div className="submissions-container">
          <h2>Submissions</h2>
          <p style={{ color: 'red' }}>Error: {error}</p>
          <button onClick={fetchSubmissions}>Retry</button>
        </div>
      </main>
    );
  }

  return (
    <main className="App-main">
      <div className="submissions-container">
        <h2>Submissions ({submissions.length})</h2>
        {submissions.length === 0 ? (
          <p>No submissions found. Submit some labeled images first!</p>
        ) : (
          <div className="submissions-grid">
            {submissions.map((submission) => (
              <div key={submission.id} className="submission-card">
                <img 
                  src={submission.image_base64} 
                  alt={`Digit ${submission.label}`}
                  className="submission-image"
                />
                <div className="submission-info">
                  <div className="submission-label">Label: {submission.label}</div>
                  <div className="submission-date">{formatDate(submission.submission_date)}</div>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </main>
  );
};

export default SubmissionsScreen;