using System;
using UnityEngine;

public class PipeController : MonoBehaviour
{
    [SerializeField] private float moveSpeed = 2f;
    [SerializeField] private float hideXPosition = -10f;
    [SerializeField] private float boruAraligi = 3.5f;
    private PipeSpawner spawner;
    private ScoreZone scoreZone;

    private Transform pipeUp;
    private Transform pipeDown;
    private BoxCollider2D scoreCollider;
    private float halfUp;          // PipeUp collider'ının yarı yüksekliği (yerel)
    private float halfDown;        // PipeDown collider'ının yarı yüksekliği (yerel)
    private float gapCenterLocal;  // Boşluk merkezinin Pipes'a göre yerel y'si

    private float genlik;
    private float frekans;
    private float faz;
    private float tabanY;
    private float gecenSure;
    private float dikeyHiz;

    public float DikeyHiz => dikeyHiz;

    public float MoveSpeed
    {
        get => moveSpeed;
        set => moveSpeed = value;
    }

    public float BoruAraligi
    {
        get => boruAraligi;
        set
        {
            boruAraligi = value;
            ApplyGap();
        }
    }

    public float GapCenterY => transform.position.y + gapCenterLocal * transform.lossyScale.y;
    public float GapTop => GapCenterY + boruAraligi * 0.5f * transform.lossyScale.y;
    public float GapBottom => GapCenterY - boruAraligi * 0.5f * transform.lossyScale.y;

    void Awake()
    {
        scoreZone = GetComponentInChildren<ScoreZone>();
        scoreCollider = scoreZone.GetComponent<BoxCollider2D>();
        pipeUp = transform.Find("PipeUp");
        pipeDown = transform.Find("PipeDown");

        halfUp = pipeUp.GetComponent<BoxCollider2D>().size.y * pipeUp.localScale.y * 0.5f;
        halfDown = pipeDown.GetComponent<BoxCollider2D>().size.y * pipeDown.localScale.y * 0.5f;

        // Merkez prefab'taki mevcut yerleşimden hesaplanır (varsayılan prefab'ta -1.5).
        float gapTopLocal = pipeUp.localPosition.y - halfUp;
        float gapBottomLocal = pipeDown.localPosition.y + halfDown;
        gapCenterLocal = (gapTopLocal + gapBottomLocal) * 0.5f;

        ApplyGap();
    }

    private void ApplyGap()
    {
        if (pipeUp == null) return; // Awake'ten önce çağrıldıysa Awake uygulayacak

        float half = boruAraligi * 0.5f;

        Vector3 up = pipeUp.localPosition;
        up.y = gapCenterLocal + half + halfUp;
        pipeUp.localPosition = up;

        Vector3 down = pipeDown.localPosition;
        down.y = gapCenterLocal - half - halfDown;
        pipeDown.localPosition = down;

        // ScoreTrigger: merkezi boşluk merkezinde, yüksekliği boşluk kadar.
        Transform st = scoreZone.transform;
        Vector3 sp = st.localPosition;
        sp.y = gapCenterLocal;
        st.localPosition = sp;
        scoreCollider.offset = new Vector2(scoreCollider.offset.x, 0f);
        scoreCollider.size = new Vector2(scoreCollider.size.x, boruAraligi / st.localScale.y);
    }

    public void StartMotion(float tabanY, float genlik, float frekans, float faz)
    {
        this.tabanY = tabanY;
        this.genlik = genlik;
        this.frekans = frekans;
        this.faz = faz;
        gecenSure = 0;
        ApplyVertical();
    }

    private void ApplyVertical()
    {
        if (genlik <= 0f)
        {
            dikeyHiz = 0f;
            return;
        }
        float w = 2f * Mathf.PI * frekans;
        float aci = w * gecenSure + faz;

        Vector3 pos = transform.position;
        pos.y = tabanY + genlik * Mathf.Sin(aci);
        transform.position = pos;

        dikeyHiz = genlik * w * Mathf.Cos(aci);
    }

    void OnEnable()
    {
        scoreZone.ResetScoreZone();
    }

    private void FixedUpdate()
    {
        if (GameManager.Instance.GameState != GameState.Playing) return;

        transform.position += Vector3.left * moveSpeed * Time.fixedDeltaTime;

        gecenSure += Time.fixedDeltaTime;
        ApplyVertical();

        if(transform.position.x < hideXPosition)
        {
            spawner.ReturntoPool(this);
        }
    }
    public void Initialize(PipeSpawner pipeSpawner)
    {
        spawner = pipeSpawner;
    }
}
