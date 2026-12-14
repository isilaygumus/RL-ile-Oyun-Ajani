using UnityEngine;
using System.Collections;
using System.Collections.Generic;


public class PipeSpawner : MonoBehaviour
{
    [SerializeField] private GameObject pipePrefab;
    // Ardışık borular arası yatay mesafe (eski: 2 sn × hız 2 = 4 birim)
    [SerializeField] private float spawnDistance = 4f;
    [SerializeField] private float heightOffset = 1.8f;
    [SerializeField] private int poolSize = 10;
    // Boruların doğduğu dünya x'i; kameradan/pencere boyutundan bağımsız.
    [SerializeField] private float spawnX = 10.5f;

    [Header("Bölüm")]
    [SerializeField] private int bolum = 1;

    [Header("2.bölüm: hareketli borular")]
    [SerializeField] private float bolum2Genlik = 0.8f;
    [SerializeField] private float bolum2Frekans = 0.4f;

    private float boruGenlik;
    private float boruFrekans;
    public int Bolum => bolum;

    private float distance;   // son borudan beri kayılan mesafe
    private float kaymaHizi;  // boruların şu anki hızı
    private Queue<PipeController> pipePool = new Queue<PipeController>();
    private List<PipeController> allPipes = new List<PipeController>();
    private System.Random rng = new System.Random(0);

    private void Awake()
    {
        SetSpawnPosition();
        CreatePool();
        SetBolum(bolum);
    }

    private void FixedUpdate()
    {
        if (GameManager.Instance.GameState != GameState.Playing) return;

        distance += kaymaHizi * Time.fixedDeltaTime;

        while(distance > spawnDistance)
        {
            SpawnPipe();
            distance -= spawnDistance;
        }
    }

    private void SetSpawnPosition()
    {
        Vector3 pos = transform.position;
        pos.x = spawnX;

        transform.position = pos;
    }

    private void CreatePool()
    {
        for (int i = 0; i < poolSize; i++)
        {
            GameObject pipeObj = Instantiate(pipePrefab);
            pipeObj.SetActive(false);

            PipeController pipe = pipeObj.GetComponent<PipeController>();
            pipe.Initialize(this);
            
            pipePool.Enqueue(pipe);
            allPipes.Add(pipe);
        }

        // Başlangıç hızı prefab'taki PipeController.moveSpeed (2).
        if (allPipes.Count > 0) kaymaHizi = allPipes[0].MoveSpeed;
    }

    private void SpawnPipe()
    {
        if (pipePool.Count == 0)
        {
            Debug.Log("there is no pipes in list");
            return; 
        }
        PipeController pipe = pipePool.Dequeue();

        float aralik = Mathf.Max(0f, heightOffset - boruGenlik);
        float randomY = (float)(rng.NextDouble() * 2.0 * aralik - aralik);
        pipe.transform.position = transform.position + new Vector3(0, randomY, 0);

        float faz = 0f;
        if (boruGenlik > 0f) faz = (float)(rng.NextDouble() * 2.0 * Mathf.PI);

        pipe.StartMotion(transform.position.y + randomY, boruGenlik, boruFrekans, faz);

        pipe.gameObject.SetActive(true);    
    }

    public void ReturntoPool(PipeController pipe)
    {
        pipe.gameObject.SetActive(false);
        pipePool.Enqueue(pipe);
    }

    // Boru yarı genişliği: collider genişliği 0.5 * scale 2.5 / 2
    private const float PipeHalfWidth = 0.625f;

    /// x'in önündeki (sağ kenarı x'i henüz geçmemiş) aktif borular, x'e göre artan sırada.
    public List<PipeController> GetPipesAhead(float x)
    {
        List<PipeController> result = new List<PipeController>();
        foreach (PipeController pipe in allPipes)
        {
            if (pipe == null) continue; // sahne kapanırken yok edilmiş olabilir
            if (!pipe.gameObject.activeSelf) continue;
            if (pipe.transform.position.x + PipeHalfWidth > x)
            {
                result.Add(pipe);
            }
        }
        result.Sort((a, b) => a.transform.position.x.CompareTo(b.transform.position.x));
        return result;
    }

    public void SetBolum(int yeniBolum)
    {
        switch (yeniBolum)
        {
            case 1:
                boruGenlik = 0f;
                boruFrekans = 0f;
                break;
            case 2: 
                boruGenlik = bolum2Genlik;
                boruFrekans = bolum2Frekans;
                break;
            default:
                Debug.LogWarning($"Bilinmeyen bölüm {yeniBolum}, 1.bölüm kullanılıyor.");

                yeniBolum = 1;
                boruGenlik = 0f;
                boruFrekans = 0f;
                break;
        }
        bolum = yeniBolum;
    }

    public void SetParameters(float kaymaHizi, float boruAraligi)
    {
        this.kaymaHizi = kaymaHizi;
        foreach (PipeController pipe in allPipes)
        {
            pipe.MoveSpeed = kaymaHizi;
            pipe.BoruAraligi = boruAraligi;
        }
    }

    public void ResetSpawner(int tohum = 0)
    {
        rng = new System.Random(tohum);
        distance = 0f;
        pipePool.Clear();   

        foreach(PipeController pipe in allPipes)
        {
            pipe.gameObject.SetActive(false);   
            pipePool.Enqueue(pipe);  
        }
    }

}
