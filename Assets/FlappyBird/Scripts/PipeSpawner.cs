using UnityEngine.Serialization;  
using UnityEngine;
using System.Collections;
using System.Collections.Generic;


public class PipeSpawner : MonoBehaviour
{
    [SerializeField] private GameObject pipePrefab;
   
    [SerializeField] private float spawnDistance = 4f;
    [SerializeField] private float heightOffset = 1.8f;
    [SerializeField] private int poolSize = 10;
    [SerializeField] private float spawnX = 10.5f;

    [Header("Bölüm")]
    [SerializeField] private int bolum = 1;

    [Header("2.bölüm: hareketli borular")]
    [SerializeField] private float bolum2Genlik = 0.8f;
    [SerializeField] private float bolum2Frekans = 0.4f;

    private float boruGenlik;
    private float boruFrekans;
    public int Bolum => bolum;

    [Header("Level 3: snowballs")]  
    [FormerlySerializedAs("hazardPrefab")]  
    [SerializeField] private GameObject snowballPrefab;  
    [FormerlySerializedAs("hazardPoolSize")]  
    [SerializeField] private int snowballPoolSize = 5;  

    [FormerlySerializedAs("hazardSpawnChance")]  
    [SerializeField, Range(0f, 1f)] private float snowballSpawnChance = 0.5f;  
    [FormerlySerializedAs("hazardHeightRange")]  
    [SerializeField] private float snowballHeightRange = 0.8f;  
    [FormerlySerializedAs("hazardFlySpeed")]  
    [SerializeField] private float snowballFlySpeed = 1f;  

    private bool snowballsEnabled;       
    private bool halfwayDone;           
    private float gapCenterOffset;     
    private float playerX;              
    private System.Random snowballRng = new System.Random(1);  
    private Queue<SnowballController> snowballPool = new Queue<SnowballController>();  
    private List<SnowballController> allSnowballs = new List<SnowballController>();  

    private float distance;   
    private float kaymaHizi;  
    private Queue<PipeController> pipePool = new Queue<PipeController>();
    private List<PipeController> allPipes = new List<PipeController>();
    private System.Random rng = new System.Random(0);

    private void Awake()
    {
        SetSpawnPosition();
        PlayerController player = FindObjectOfType<PlayerController>();  
        playerX = player != null ? player.transform.position.x : 0f;  
        CreatePool();
        SetBolum(bolum);
    }

    private void FixedUpdate()
    {
        if (GameManager.Instance.GameState != GameState.Playing) return;

        distance += kaymaHizi * Time.fixedDeltaTime;

      
        if (snowballsEnabled && !halfwayDone && distance > spawnDistance * 0.5f)  
        {
            TrySpawnSnowball();  
            halfwayDone = true;  
        }

        while(distance > spawnDistance)
        {
            SpawnPipe();
            distance -= spawnDistance;
            halfwayDone = false;  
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

   
        if (allPipes.Count > 0) kaymaHizi = allPipes[0].MoveSpeed;

        if (allPipes.Count > 0) gapCenterOffset = allPipes[0].GapCenterY - allPipes[0].transform.position.y;  

        if (snowballPrefab == null) return;  
        for (int i = 0; i < snowballPoolSize; i++)  
        {
            GameObject snowballObj = Instantiate(snowballPrefab);  
            snowballObj.SetActive(false);  

            SnowballController snowball = snowballObj.GetComponent<SnowballController>();  
            snowball.Initialize(this);  
            snowball.MoveSpeed = kaymaHizi + snowballFlySpeed;  

            snowballPool.Enqueue(snowball);  
            allSnowballs.Add(snowball);  
        }
    }

    private void TrySpawnSnowball()  
    {
  
        if (snowballRng.NextDouble() >= snowballSpawnChance) return;  
        float y = (float)(snowballRng.NextDouble() * 2.0 * snowballHeightRange - snowballHeightRange);  

        if (snowballPool.Count == 0)  
        {
            Debug.LogWarning("No snowballs left in the pool (missing prefab or pool too small).");  
            return;  
        }

        float toPlayer = transform.position.x - playerX;  
        float startX = playerX + toPlayer * (kaymaHizi + snowballFlySpeed) / Mathf.Max(kaymaHizi, 0.01f);  

        SnowballController snowball = snowballPool.Dequeue();  
        snowball.transform.position = new Vector3(startX, transform.position.y + gapCenterOffset + y, transform.position.z);  
        snowball.gameObject.SetActive(true);  
    }

    public void ReturnSnowballToPool(SnowballController snowball)  
    {
        snowball.gameObject.SetActive(false);  
        snowballPool.Enqueue(snowball);  
    }

    
    public List<SnowballController> GetSnowballsAhead(float x)  
    {
        List<SnowballController> result = new List<SnowballController>();  
        foreach (SnowballController snowball in allSnowballs)  
        {
            if (snowball == null) continue; 
            if (!snowball.gameObject.activeSelf) continue;  
            if (snowball.transform.position.x + snowball.Radius > x)  
            {
                result.Add(snowball);  
            }
        }
        result.Sort((a, b) => a.transform.position.x.CompareTo(b.transform.position.x));  
        return result;  
    }

    private void SpawnPipe()
    {
        if (pipePool.Count == 0)
        {
            Debug.Log("there is no pipes in list");
            return; 
        }
        PipeController pipe = pipePool.Dequeue();

        float aralik = heightOffset;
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

    
    private const float PipeHalfWidth = 0.625f;


    public List<PipeController> GetPipesAhead(float x)
    {
        List<PipeController> result = new List<PipeController>();
        foreach (PipeController pipe in allPipes)
        {
            if (pipe == null) continue; 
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
                snowballsEnabled = false;  
                break;
            case 2: 
                boruGenlik = bolum2Genlik;
                boruFrekans = bolum2Frekans;
                snowballsEnabled = false;  
                break;  
            case 3:  
                boruGenlik = 0f;  
                boruFrekans = 0f;  
                snowballsEnabled = true;  
                if (snowballPrefab == null) Debug.LogWarning("Level 3 needs Snowball Prefab on PipeSpawner.");  
                break;
            default:
                Debug.LogWarning($"Bilinmeyen bölüm {yeniBolum}, 1.bölüm kullanılıyor.");

                yeniBolum = 1;
                boruGenlik = 0f;
                boruFrekans = 0f;
                snowballsEnabled = false;  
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
        foreach (SnowballController snowball in allSnowballs)  
        {
            snowball.MoveSpeed = kaymaHizi + snowballFlySpeed;  
        }
    }

    public void ResetSpawner(int tohum = 0)
    {
        rng = new System.Random(tohum);
        snowballRng = new System.Random(tohum + 1);  
        distance = 0f;
        halfwayDone = false;  
        pipePool.Clear();   

        foreach(PipeController pipe in allPipes)
        {
            pipe.gameObject.SetActive(false);   
            pipePool.Enqueue(pipe);  
        }

        snowballPool.Clear();  
        foreach (SnowballController snowball in allSnowballs)  
        {
            snowball.gameObject.SetActive(false);  
            snowballPool.Enqueue(snowball);  
        }
    }

}
