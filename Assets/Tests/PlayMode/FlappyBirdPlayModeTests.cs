using System;
using System.Collections;
using System.Collections.Generic;
using System.Reflection;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.TestTools;

public class FlappyBirdPlayModeTests
{
    private const string SceneName = "MainScene";

    private GameManager gm;
    private PipeSpawner spawner;
    private PlayerController player;
    private Rigidbody2D playerBody;

    [UnitySetUp]
    public IEnumerator SetUp()
    {
        SceneManager.LoadScene(SceneName);
        // Sahne yüklensin, Awake/Start'lar ve GameManager'ın "bir kare sonra"
        // coroutine'i çalışsın, varsa Academy'nin ilk reset'i olsun.
        yield return null;
        yield return null;
        yield return null;
        yield return new WaitForFixedUpdate();

        gm = GameManager.Instance;
        spawner = UnityEngine.Object.FindObjectOfType<PipeSpawner>();
        player = UnityEngine.Object.FindObjectOfType<PlayerController>();
        Assert.IsNotNull(gm, "GameManager bulunamadı");
        Assert.IsNotNull(spawner, "PipeSpawner bulunamadı");
        Assert.IsNotNull(player, "PlayerController bulunamadı");
        playerBody = player.GetComponent<Rigidbody2D>();

        // Sahnedeki Inspector ayarından bağımsız olarak eğitim modunu aç
        // (OnGameOver yalnızca eğitim modunda tetikleniyor).
        typeof(GameManager)
            .GetField("egitimModu", BindingFlags.NonPublic | BindingFlags.Instance)
            .SetValue(gm, true);

        Time.timeScale = 20f; // testler hızlı bitsin
    }

    [TearDown]
    public void TearDown()
    {
        Time.timeScale = 1f;
    }

    // (1) Aynı tohum -> ilk 5 borunun yükseklikleri birebir aynı.
    [UnityTest]
    public IEnumerator AyniTohum_IlkBesBoruAyniYukseklikte()
    {
        var ilk = new List<float>();
        var ikinci = new List<float>();

        yield return BoruYukseklikleriniKaydet(1234, 5, ilk);
        yield return BoruYukseklikleriniKaydet(1234, 5, ikinci);

        Assert.AreEqual(5, ilk.Count, "İlk çalıştırmada 5 boru üretilmedi");
        Assert.AreEqual(5, ikinci.Count, "İkinci çalıştırmada 5 boru üretilmedi");
        CollectionAssert.AreEqual(ilk, ikinci);
    }

    // (2) Kuş zemine düşünce OnGameOver tetiklenir.
    [UnityTest]
    public IEnumerator ZemineDusunce_OnGameOverTetiklenir()
    {
        bool gameOver = false;
        int aktifBoruSayisi = -1;
        Action handler = () =>
        {
            gameOver = true;
            aktifBoruSayisi = spawner.GetPipesAhead(float.NegativeInfinity).Count;
        };
        gm.OnGameOver += handler;

        gm.ResetForEpisode(0);
        // Hiç zıplamadan serbest düşüş; ilk boru 2 sn sonra çıkar, kuş
        // ondan çok önce zemine ulaşır.
        yield return Bekle(() => gameOver, 500);

        gm.OnGameOver -= handler;

        Assert.IsTrue(gameOver, "Zemine düşünce OnGameOver tetiklenmedi");
        Assert.AreEqual(0, aktifBoruSayisi,
            "Çarpışma anında ekranda boru vardı; çarpışma zeminden olmayabilir");
    }

    // (3) Bir boşluktan geçince skor tam 1 artar.
    [UnityTest]
    public IEnumerator BosluktanGecince_Skor1Artar()
    {
        bool gameOver = false;
        int skorOlayi = 0;
        Action onGameOver = () => gameOver = true;
        Action onScore = () => skorOlayi++;
        gm.OnGameOver += onGameOver;
        gm.OnScore += onScore;

        gm.ResetForEpisode(42);
        player.Yercekimi = 0f; // kuş hızı 0 olduğu için yerinde asılı kalır

        PipeController boru = null;
        yield return Bekle(() => (boru = IlkBoru()) != null, 300);
        Assert.IsNotNull(boru, "Boru üretilmedi");

        // Kuşu ilk borunun boşluk merkezine yerleştir.
        Vector2 pos = playerBody.position;
        pos.y = boru.GapCenterY;
        playerBody.position = pos;
        player.transform.position = new Vector3(pos.x, pos.y, player.transform.position.z);

        int onceki = gm.CurrentScore;
        float kusX = player.transform.position.x;

        // Boru kuşu tamamen geçene kadar bekle.
        yield return Bekle(() => gameOver || boru.transform.position.x < kusX - 1.5f, 1000);

        gm.OnGameOver -= onGameOver;
        gm.OnScore -= onScore;

        Assert.IsFalse(gameOver, "Kuş boşluktan geçerken çarptı");
        Assert.AreEqual(onceki + 1, gm.CurrentScore, "Skor tam 1 artmadı");
        Assert.AreEqual(1, skorOlayi, "OnScore tam 1 kez tetiklenmedi");
    }

    // --- Yardımcılar ---

    private IEnumerator BoruYukseklikleriniKaydet(int tohum, int adet, List<float> yukseklikler)
    {
        gm.ResetForEpisode(tohum);
        // Kuşu dondur: fizik kapalıyken hareket etmez ve çarpışmaz,
        // böylece borular kesintisiz üretilir.
        playerBody.simulated = false;

        var gorulen = new HashSet<PipeController>();
        for (int adim = 0; adim < 2000 && yukseklikler.Count < adet; adim++)
        {
            yield return new WaitForFixedUpdate();
            foreach (PipeController p in spawner.GetPipesAhead(float.NegativeInfinity))
            {
                if (gorulen.Add(p)) yukseklikler.Add(p.transform.position.y);
            }
        }
    }

    private PipeController IlkBoru()
    {
        List<PipeController> borular = spawner.GetPipesAhead(float.NegativeInfinity);
        return borular.Count > 0 ? borular[0] : null;
    }

    private static IEnumerator Bekle(Func<bool> kosul, int maxFizikAdimi)
    {
        for (int i = 0; i < maxFizikAdimi && !kosul(); i++)
        {
            yield return new WaitForFixedUpdate();
        }
    }
}
