using System.Collections;
using TMPro;
using UnityEngine;

public class GameManager : MonoBehaviour
{
    public static GameManager Instance {get; private set;}

    [Header("Start Screen")]
    [SerializeField] private GameObject logo;
    [SerializeField] private GameObject playButton;
    

    [Header("Score")]
    [SerializeField] private TMP_Text score;

    [Header("Game Ready Seciton")]
    [SerializeField] private GameObject gameReadyPanel;
    

    [Header("Game Over Panel")]
    [SerializeField] private GameObject gameOverPanel;
    [SerializeField] private TMP_Text gameOverScore;
    [SerializeField] private TMP_Text gameOverBestScore;

    [Header("References")]
    [SerializeField] private PlayerController playerController;
    [SerializeField] private PipeSpawner pipeSpawner;

    [Header("Camera Shake")]
    [SerializeField] private float shakeDuration = 0.2f;
    [SerializeField] private float shakeAmount = 0.05f;

    [Header("Training")]
    [SerializeField] private bool egitimModu = false;
    public bool EgitimModu => egitimModu;

    public event System.Action OnGameOver;
    public event System.Action OnScore;

    private float lastResetFixedTime = -1f;


    private const string BEST_SCORE_KEY = "BestScore";
    private GameState gameState = GameState.Home;
    public GameState GameState => gameState; 
    private Camera mainCamera;
    private int currentScore;
    public int CurrentScore{
        get => currentScore;
        set{
            currentScore = value;
            score.text = currentScore.ToString();
        }
    }

    public int BestScore
    {
        get => PlayerPrefs.GetInt(BEST_SCORE_KEY,0);
        set
        {
            PlayerPrefs.SetInt(BEST_SCORE_KEY, value);
        }
    }

    private void Awake()
    {
        if (Instance != null && Instance != this)
        {
            Destroy(gameObject);
            return;
            
        } 
        Instance = this;
        mainCamera = Camera.main;
    }

    private void Start()
    {
        if (egitimModu)
        {
            logo.SetActive(false);
            playButton.SetActive(false);
            gameOverPanel.SetActive(false);
            gameReadyPanel.SetActive(false);
            score.gameObject.SetActive(true);
            StartCoroutine(StartTrainingNextFrame());
            return;
        }

        gameState = GameState.Home;
        logo.SetActive(true);
        playButton.SetActive(true);

        gameOverPanel.SetActive(false);
        gameReadyPanel.SetActive(false);
        score.gameObject.SetActive(false);

    }

    public void PlayButtonclick()
    {
        Time.timeScale = 1f;
        gameState = GameState.GetReady;
        CurrentScore = 0;

        logo.SetActive(false);
        playButton.SetActive(false);
        

        gameOverPanel.SetActive(false);
        gameReadyPanel.SetActive(true);
        score.gameObject.SetActive(true);

        ResetGame();
    }

    private void ResetGame()
    {
        playerController.ResetPlayer();   
        pipeSpawner.ResetSpawner();
    }

    // PlayerController.Start kuşun fiziğini kapattığı için, tüm Start'lar
    // bittikten sonra (bir kare sonra) ilk episode'u başlat.
    private IEnumerator StartTrainingNextFrame()
    {
        yield return null;
        // Agent zaten bir episode başlattıysa (Playing) onun tohumunu ezme.
        if (gameState != GameState.Playing) ResetForEpisode(0);
    }

    public void ResetForEpisode(int tohum)
    {
        // Time.timeScale'e dokunulmaz: eğitimde ML-Agents ayarlar.
        lastResetFixedTime = Time.fixedTime;
        CurrentScore = 0;
        playerController.ResetPlayer();
        pipeSpawner.ResetSpawner(tohum);
        gameState = GameState.Playing;
        playerController.GetComponent<Rigidbody2D>().simulated = true;
    }

    public void GamePlay()
    {
        if (egitimModu) return;
        gameState = GameState.Playing;
        gameReadyPanel.SetActive(false);
    }

    public void PrepareGetReady()
    {
        if (egitimModu) return;
        gameState = GameState.GetReady;
        gameOverPanel.SetActive(false);
        gameReadyPanel.SetActive(true);
    }

    public void GameOver()
    {
        // Reset'le aynı fizik adımında gelen (önceki episode'a ait) çarpışmaları yok say.
        if (Time.fixedTime == lastResetFixedTime) return;

        gameState = GameState.GameOver;

        if (egitimModu)
        {
            OnGameOver?.Invoke();
            return;
        }

        StartCoroutine(ShakeCamera());
        score.gameObject.SetActive(false);
        gameOverPanel.SetActive(true);
        playButton.SetActive(true);

        if (pipeSpawner != null)
        {
            pipeSpawner.ResetSpawner();
        }

        gameOverScore.text = CurrentScore.ToString();

        if (CurrentScore > BestScore)
        {
            BestScore = CurrentScore;
        }
        gameOverBestScore.text = BestScore.ToString();
    }
    IEnumerator ShakeCamera()
    {
        Vector3 originalPos = mainCamera.transform.position;
        float timer = 0;

        while(timer < shakeDuration)
        {
            timer += Time.deltaTime;
            float x = Random.Range(-shakeAmount, shakeAmount);
            float y = Random.Range(-shakeAmount, shakeAmount);

            mainCamera.transform.position = originalPos + new Vector3(x,y,0);

            yield return null;
        }
        mainCamera.transform.position = originalPos;
    }

    public void AddScore()
    {
        if(gameState != GameState.Playing) return;
        CurrentScore++;
        OnScore?.Invoke();
    }
}
