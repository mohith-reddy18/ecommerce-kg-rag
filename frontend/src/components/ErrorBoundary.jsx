import React from "react";
import { AlertCircle, RefreshCw } from "lucide-react";

export default class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, errorMessage: "" };
  }

  static getDerivedStateFromError(error) {
    return {
      hasError: true,
      errorMessage: error?.message || "An unexpected UI error occurred.",
    };
  }

  componentDidCatch(error) {
    // Keep error handling self-contained without logging sensitive payloads.
    if (import.meta.env.DEV) {
      console.error("ErrorBoundary caught render error:", error);
    }
  }

  handleReset = () => {
    this.setState({ hasError: false, errorMessage: "" });
    if (typeof this.props.onReset === "function") {
      this.props.onReset();
    }
  };

  render() {
    if (this.state.hasError) {
      return (
        <div className="panel-card empty-panel" role="alert">
          <AlertCircle size={32} className="empty-icon" />
          <h2>Something went wrong rendering this view</h2>
          <p className="muted-text">{this.state.errorMessage}</p>
          <button type="button" className="btn-primary" onClick={this.handleReset}>
            <RefreshCw size={15} />
            <span>Reset View</span>
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

