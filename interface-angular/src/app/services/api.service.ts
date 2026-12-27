import { Injectable, inject } from '@angular/core';
import { HttpClient, HttpEvent } from '@angular/common/http';
import { Observable, firstValueFrom } from 'rxjs';
import { environment } from '../../environments/environment';
import {
  AnalysisResponse,
  FestivalsResponse,
  HealthResponse,
  HistoryDetailResponse,
  HistoryListResponse,
} from '../models/api.models';

/**
 * API Service - Centralized service for backend communication
 * Base URL: /api (proxied through nginx in production)
 */
@Injectable({
  providedIn: 'root'
})
export class ApiService {
  private readonly baseUrl = environment.apiBaseUrl;
  private http = inject(HttpClient);

  // ==========================================
  // Health Check
  // ==========================================
  
  /**
   * Check backend health status
   * GET /api/health
   */
  async checkHealth(): Promise<HealthResponse | null> {
    try {
      return await firstValueFrom(
        this.http.get<HealthResponse>(`${this.baseUrl}/health`)
      );
    } catch (error) {
      this.logError('Health check failed', error);
      return null;
    }
  }

  /**
   * Check if backend is available
   */
  async isBackendAvailable(): Promise<boolean> {
    const health = await this.checkHealth();
    return health?.status === 'healthy';
  }

  // ==========================================
  // Festivals
  // ==========================================

  /**
   * Get list of supported festivals
   * GET /api/festivals
   */
  async getFestivals(): Promise<FestivalsResponse | null> {
    try {
      return await firstValueFrom(
        this.http.get<FestivalsResponse>(`${this.baseUrl}/festivals`)
      );
    } catch (error) {
      this.logError('Failed to fetch festivals', error);
      return null;
    }
  }

  // ==========================================
  // Media Analysis (Video/Image)
  // ==========================================

  /**
   * Upload an image or video and look for heritage signs in it.
   * POST /api/analyze
   *
   * Emits upload progress first, then the response. Unsubscribing cancels the request.
   * The language spares the English page a wait: it does not show the question Gemini writes in Vietnamese.
   */
  analyzeMedia(mediaFile: File, language: string): Observable<HttpEvent<AnalysisResponse>> {
    const formData = new FormData();
    formData.append('file', mediaFile);
    formData.append('language', language);
    return this.http.post<AnalysisResponse>(`${this.baseUrl}/analyze`, formData, {
      reportProgress: true,
      observe: 'events',
    });
  }

  /**
   * Answer a clarification question. The backend reads the answer as Vietnamese free text.
   * POST /api/answer
   */
  submitAnswer(requestId: string, answer: string): Observable<AnalysisResponse> {
    return this.http.post<AnalysisResponse>(`${this.baseUrl}/answer`, { request_id: requestId, answer });
  }

  /**
   * Stop asking and decide with the evidence so far. Also ends the session,
   * which is what makes the backend delete the uploaded file.
   * POST /api/skip
   */
  skipQuestions(requestId: string): Observable<AnalysisResponse> {
    return this.http.post<AnalysisResponse>(`${this.baseUrl}/skip`, { request_id: requestId });
  }

  // ==========================================
  // History
  // ==========================================

  /**
   * Get analysis history list
   * GET /api/history
   * @param limit - Number of records (default 50)
   * @param offset - Pagination offset (default 0)
   */
  async getHistory(limit = 50, offset = 0): Promise<HistoryListResponse | null> {
    try {
      return await firstValueFrom(
        this.http.get<HistoryListResponse>(
          `${this.baseUrl}/history`,
          { params: { limit: limit.toString(), offset: offset.toString() } }
        )
      );
    } catch (error) {
      this.logError('Failed to fetch history', error);
      return null;
    }
  }

  /**
   * Get history detail by ID
   * GET /api/history/:id
   * @param historyId - History record ID
   */
  async getHistoryDetail(historyId: string): Promise<HistoryDetailResponse | null> {
    try {
      return await firstValueFrom(
        this.http.get<HistoryDetailResponse>(`${this.baseUrl}/history/${historyId}`)
      );
    } catch (error) {
      this.logError('Failed to fetch history detail', error);
      return null;
    }
  }

  /**
   * Delete a history record
   * DELETE /api/history/:id
   * @param historyId - History record ID to delete
   */
  async deleteHistory(historyId: string): Promise<boolean> {
    try {
      await firstValueFrom(
        this.http.delete(`${this.baseUrl}/history/${historyId}`)
      );
      return true;
    } catch (error) {
      this.logError('Failed to delete history', error);
      return false;
    }
  }

  /**
   * Clear all history records
   * DELETE /api/history
   */
  async clearAllHistory(): Promise<{ deletedCount: number } | null> {
    try {
      const response = await firstValueFrom(
        this.http.delete<{ message: string; deleted_count: number }>(
          `${this.baseUrl}/history`
        )
      );
      return { deletedCount: response.deleted_count };
    } catch (error) {
      this.logError('Failed to clear history', error);
      return null;
    }
  }

  private logError(message: string, error: unknown): void {
    console.error(`[API Service] ${message}:`, error);
  }
}
